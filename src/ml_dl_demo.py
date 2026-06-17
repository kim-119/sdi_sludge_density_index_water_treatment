import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
import torch
import torch.nn as nn

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "images")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LEN = 24
BATCH_SIZE = 16
HIDDEN_SIZE = 64
EPOCHS = 60
PATIENCE = 10
FEATURES = ["Q", "influent_SS", "influent_BOD", "MLSS", "SV", "SVI", "SDI", "DO", "temp", "return_ratio"]


def make_synthetic_data(n=2400):
    t = np.arange(n)
    daily = np.sin(2 * np.pi * t / 24)
    weekly = np.sin(2 * np.pi * t / (24 * 7))

    Q = 10000 + 2000 * daily + 500 * weekly + np.random.normal(0, 300, n)
    influent_SS = 200 + 50 * np.sin(2 * np.pi * t / 24 + 0.5) + np.random.normal(0, 15, n)
    influent_BOD = 0.8 * influent_SS + np.random.normal(0, 12, n)
    MLSS = 3000 + 300 * weekly + np.random.normal(0, 120, n)
    svi_base = 110 + 30 * np.sin(2 * np.pi * t / (24 * 10)) + np.random.normal(0, 8, n)
    SV = (MLSS / 1000.0) * svi_base
    SVI = SV / (MLSS / 1000.0)
    SDI = 100.0 / SVI
    DO = 2.0 + 0.5 * daily + np.random.normal(0, 0.2, n)
    temp = 20 + 5 * weekly + np.random.normal(0, 1.0, n)
    return_ratio = 0.6 + 0.1 * daily + np.random.normal(0, 0.03, n)

    sludge = (
        0.045 * Q * influent_SS / 1000.0
        + 1.2 * MLSS
        + 800 * return_ratio
        + 5.0 * SVI
        + 300 * daily
        + np.random.normal(0, 250, n)
    )

    df = pd.DataFrame({
        "Q": Q, "influent_SS": influent_SS, "influent_BOD": influent_BOD,
        "MLSS": MLSS, "SV": SV, "SVI": SVI, "SDI": SDI,
        "DO": DO, "temp": temp, "return_ratio": return_ratio,
        "sludge_production": sludge,
    })
    return df


def make_sequences(X, y, seq_len):
    xs, ys = [], []
    for i in range(len(X) - seq_len):
        xs.append(X[i:i + seq_len])
        ys.append(y[i + seq_len])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


class RNNRegressor(nn.Module):
    def __init__(self, n_features, hidden, bidirectional):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True, bidirectional=bidirectional)
        out_dim = hidden * (2 if bidirectional else 1)
        self.fc = nn.Linear(out_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


def metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return rmse, mae, r2


def save_plot(name, title, y_true, y_pred, rmse, mae, r2):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    show = min(200, len(y_true))
    axes[0].plot(range(show), y_true[:show], label="실제값", color="#1b4f72", linewidth=1.6)
    axes[0].plot(range(show), y_pred[:show], label="예측값", color="#e67e22", linewidth=1.4, alpha=0.85)
    axes[0].set_title("테스트 구간 예측 (예시 데이터, 앞 %d개)" % show)
    axes[0].set_xlabel("시간 인덱스")
    axes[0].set_ylabel("슬러지 발생량 (예시 단위)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].scatter(y_true, y_pred, s=10, alpha=0.4, color="#2e86c1")
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    axes[1].plot([lo, hi], [lo, hi], color="#c0392b", linewidth=1.2)
    axes[1].set_title("실제값 vs 예측값")
    axes[1].set_xlabel("실제값")
    axes[1].set_ylabel("예측값")
    axes[1].grid(alpha=0.3)

    fig.suptitle("%s  |  RMSE=%.1f  MAE=%.1f  R2=%.3f" % (title, rmse, mae, r2), fontsize=15, fontweight="bold")
    fig.text(0.5, 0.005, "※ 합성 예시 데이터 기반 학습 결과 — 실제 운영 성능이 아님", ha="center", fontsize=10, color="#7f8c8d")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main():
    df = make_synthetic_data()
    n = len(df)
    split = int(n * 0.8)

    X = df[FEATURES].values
    y = df["sludge_production"].values

    x_scaler = StandardScaler().fit(X[:split])
    y_scaler = StandardScaler().fit(y[:split].reshape(-1, 1))
    Xs = x_scaler.transform(X)
    ys = y_scaler.transform(y.reshape(-1, 1)).ravel()

    results = {}

    rf = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)
    rf.fit(X[:split], y[:split])
    rf_pred = rf.predict(X[split:])
    results["RandomForest"] = (y[split:], rf_pred, metrics(y[split:], rf_pred))

    xgb = XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.9,
                       colsample_bytree=0.9, random_state=SEED, n_jobs=-1)
    xgb.fit(X[:split], y[:split])
    xgb_pred = xgb.predict(X[split:])
    results["XGBoost"] = (y[split:], xgb_pred, metrics(y[split:], xgb_pred))

    Xseq, yseq = make_sequences(Xs, ys, SEQ_LEN)
    seq_split = split - SEQ_LEN
    Xtr, Xte = Xseq[:seq_split], Xseq[seq_split:]
    ytr, yte = yseq[:seq_split], yseq[seq_split:]

    Xtr_t = torch.tensor(Xtr).to(DEVICE)
    ytr_t = torch.tensor(ytr).to(DEVICE)
    Xte_t = torch.tensor(Xte).to(DEVICE)

    def train_rnn(bidirectional):
        model = RNNRegressor(len(FEATURES), HIDDEN_SIZE, bidirectional).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = nn.MSELoss()
        idx = np.arange(len(Xtr_t))
        best = float("inf")
        best_state = None
        wait = 0
        for epoch in range(EPOCHS):
            model.train()
            np.random.shuffle(idx)
            epoch_loss = 0.0
            for s in range(0, len(idx), BATCH_SIZE):
                bidx = idx[s:s + BATCH_SIZE]
                xb = Xtr_t[bidx]
                yb = ytr_t[bidx]
                opt.zero_grad()
                pred = model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                opt.step()
                epoch_loss += loss.item() * len(bidx)
            epoch_loss /= len(idx)
            if epoch_loss < best - 1e-4:
                best = epoch_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pred = model(Xte_t).cpu().numpy()
        pred = y_scaler.inverse_transform(pred.reshape(-1, 1)).ravel()
        true = y_scaler.inverse_transform(yte.reshape(-1, 1)).ravel()
        return true, pred

    lstm_true, lstm_pred = train_rnn(False)
    results["LSTM"] = (lstm_true, lstm_pred, metrics(lstm_true, lstm_pred))

    bilstm_true, bilstm_pred = train_rnn(True)
    results["Bi-LSTM"] = (bilstm_true, bilstm_pred, metrics(bilstm_true, bilstm_pred))

    files = {
        "RandomForest": "result_01_randomforest.png",
        "XGBoost": "result_02_xgboost.png",
        "LSTM": "result_03_lstm.png",
        "Bi-LSTM": "result_04_bilstm.png",
    }
    print("device:", DEVICE)
    for name, (yt, yp, (rmse, mae, r2)) in results.items():
        path = save_plot(files[name], name, np.asarray(yt), np.asarray(yp), rmse, mae, r2)
        print("%-12s RMSE=%8.1f  MAE=%8.1f  R2=%.4f  -> %s" % (name, rmse, mae, r2, os.path.basename(path)))


if __name__ == "__main__":
    main()
