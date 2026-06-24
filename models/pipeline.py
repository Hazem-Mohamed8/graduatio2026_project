#  بيتفاعل مع الثواني ويطلع ناتج مظبوط , الثواني بتاعته زي الثواني بتاعتنانا ومش بيثبت 
import os
import cv2
import json
import joblib
import numpy as np
import pandas as pd
from ultralytics import YOLO
from scipy.stats import zscore
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from scipy.ndimage import uniform_filter1d
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from skimage.measure import label, regionprops
from tensorflow.keras.models import load_model
 
# =====================
# PATHS & MODELS
# =====================
video_path              = "13.mp4"
detection_model_path    = "detection_best.pt"
segmentation_model_path = "segmentation_best.pt"
output_video_path       = "result_final_inference.mp4"
output_overlay_path     = "tracking_with_prediction.mp4"
 
detection_model = YOLO(detection_model_path)
seg_model       = YOLO(segmentation_model_path)
 
# =====================
# OPEN VIDEO
# =====================
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise RuntimeError("Cannot open video")
 
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = int(cap.get(cv2.CAP_PROP_FPS))
cap.release()
 
# =====================
# PARAMETERS
# =====================
MARGIN = 60
 
def inside_roi(cx, cy, w, h, margin):
    return (cx > margin and cx < (w - margin) and
            cy > margin and cy < (h - margin))
 
# =====================
# DETECTION + TRACKING
# =====================
rows = []
out = cv2.VideoWriter(
    output_video_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)
 
for frame_idx, r in enumerate(detection_model.track(
    source=video_path,
    stream=True,
    tracker="bytetrack.yaml",
    conf=0.6,
    imgsz=256,
    persist=True,
    verbose=False,
    vid_stride=2
)):
    frame = r.orig_img.copy()
 
    if r.boxes is not None and r.boxes.id is not None:
        boxes = r.boxes.xyxy.cpu().numpy()
        ids   = r.boxes.id.cpu().numpy()
 
        for box, tid in zip(boxes, ids):
            x1, y1, x2, y2 = map(int, box)
            tid = int(tid)
            cx, cy = (x1+x2)//2, (y1+y2)//2
 
            if not inside_roi(cx, cy, width, height, MARGIN):
                continue
 
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"ID {tid}", (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,0), 1)
 
            rows.append({"Frame": frame_idx, "ID": tid,
                         "X": cx, "Y": cy,
                         "Width": x2-x1, "Height": y2-y1})
 
    cv2.rectangle(frame, (MARGIN,MARGIN),
                  (width-MARGIN, height-MARGIN), (0,0,255), 2)
    out.write(frame)
 
out.release()
print(f"Video saved to: {output_video_path}")
 
# =====================
# TRAJECTORY CLEANING
# =====================
trajectories = pd.DataFrame(rows)
cleaned = trajectories.copy()
 
MIN_FRAMES = 15
valid_ids = cleaned.groupby("ID")["Frame"].count()
cleaned = cleaned[cleaned["ID"].isin(valid_ids[valid_ids >= MIN_FRAMES].index)]
 
motion_rows = []
for tid, traj in cleaned.groupby("ID"):
    traj = traj.sort_values("Frame")
    traj["dx"]    = traj["X"].diff().fillna(0)
    traj["dy"]    = traj["Y"].diff().fillna(0)
    traj["speed"] = np.sqrt(traj["dx"]**2 + traj["dy"]**2)
    motion_rows.append(traj)
cleaned = pd.concat(motion_rows).reset_index(drop=True)
 
cleaned = cleaned[cleaned["speed"] <= 30]
 
x_min, x_max = int(0.2*width),  int(0.8*width)
y_min, y_max = int(0.2*height), int(0.8*height)
cleaned = cleaned[
    cleaned["X"].between(x_min, x_max) &
    cleaned["Y"].between(y_min, y_max)
]
 
MIN_TRAJECTORY = 50
traj_len = cleaned.groupby("ID").apply(
    lambda x: np.sqrt((x["X"].max()-x["X"].min())**2 +
                      (x["Y"].max()-x["Y"].min())**2)
)
cleaned = cleaned[cleaned["ID"].isin(traj_len[traj_len >= MIN_TRAJECTORY].index)]
cleaned = cleaned.sort_values(["ID","Frame"]).reset_index(drop=True)
 
# ====================================
# MOTION FEATURES
# ====================================
cleaned["dx"]           = cleaned.groupby("ID")["X"].diff().fillna(0)
cleaned["dy"]           = cleaned.groupby("ID")["Y"].diff().fillna(0)
cleaned["speed"]        = np.sqrt(cleaned["dx"]**2 + cleaned["dy"]**2)
cleaned["acceleration"] = cleaned.groupby("ID")["speed"].diff().fillna(0)
cleaned["angle"]        = np.arctan2(cleaned["dy"], cleaned["dx"])
cleaned["angle_change"] = cleaned.groupby("ID")["angle"].diff().fillna(0)
cleaned["ALH"]          = cleaned.groupby("ID")["dy"].transform(
                              lambda x: x.rolling(3, min_periods=1).std())
cleaned["BCF"]          = cleaned.groupby("ID")["angle_change"].transform(
                              lambda x: (x.diff().abs() > 0.1).astype(int).cumsum())
 
tracking_df = cleaned.copy()
 
def calc_features(traj):
    start = traj.iloc[0][["X","Y"]].values
    end   = traj.iloc[-1][["X","Y"]].values
    net_displacement  = np.linalg.norm(end - start)
    trajectory_length = traj["speed"].sum()
    straightness = net_displacement / trajectory_length if trajectory_length > 0 else 0
    VCL = traj["speed"].mean()
    VSL = net_displacement / len(traj) if len(traj) > 0 else 0
    smooth_x  = uniform_filter1d(traj["X"], size=3)
    smooth_y  = uniform_filter1d(traj["Y"], size=3)
    smooth_dx = np.diff(smooth_x, prepend=smooth_x[0])
    smooth_dy = np.diff(smooth_y, prepend=smooth_y[0])
    VAP = np.mean(np.sqrt(smooth_dx**2 + smooth_dy**2))
    LIN = VSL / VCL if VCL != 0 else 0
    WOB = VAP / VCL if VCL != 0 else 0
    return pd.Series({
        "mean_speed": VCL, "max_speed": traj["speed"].max(),
        "std_speed": traj["speed"].std(),
        "mean_acceleration": traj["acceleration"].mean(),
        "max_acceleration": traj["acceleration"].max(),
        "std_acceleration": traj["acceleration"].std(),
        "trajectory_length": trajectory_length,
        "net_displacement": net_displacement,
        "straightness": straightness,
        "VCL": VCL, "VSL": VSL, "VAP": VAP,
        "LIN": LIN, "WOB": WOB,
        "mean_angle_change": traj["angle_change"].mean(),
        "std_dx": traj["dx"].std(), "std_dy": traj["dy"].std(),
        "ALH": traj["ALH"].mean(),
        "BCF": traj["BCF"].iloc[-1] - traj["BCF"].iloc[0]
    })
 
motion_features_df = tracking_df.groupby("ID").apply(calc_features).reset_index()
 
motion_features_list = [
    "mean_speed","max_speed","std_speed",
    "mean_acceleration","max_acceleration","std_acceleration",
    "trajectory_length","net_displacement","straightness",
    "VCL","VSL","VAP","LIN","WOB",
    "mean_angle_change","std_dx","std_dy","ALH","BCF"
]
 
for f in ["mean_acceleration","max_acceleration"]:
    motion_features_df[f] = -motion_features_df[f]
 
motion_scaler = MinMaxScaler()
motion_scaled = motion_features_df.copy()
motion_scaled[motion_features_list] = motion_scaler.fit_transform(
    motion_features_df[motion_features_list])
 
z = motion_scaled[motion_features_list].apply(zscore)
motion_scaled = motion_scaled[(z.abs() < 3).all(axis=1)]
 
motion_scaled["motion_score"] = motion_scaled[motion_features_list].sum(axis=1)
best_motion_df = motion_scaled.sort_values("motion_score", ascending=False).reset_index(drop=True)
 
# ====================================
# SEGMENTATION + MORPHOLOGY
# ====================================
morph_features_list = []
SEG_EVERY = 3
VID_SKIP  = 2
IMG_SIZE  = 640
last_regions = None
 
cap = cv2.VideoCapture(video_path)
frame_id = 0
 
while True:
    ret, frame = cap.read()
    if not ret:
        break
 
    if frame_id % VID_SKIP != 0:
        frame_id += 1
        continue
 
    frame_tracks = tracking_df[tracking_df["Frame"] == frame_id]
    if frame_tracks.empty:
        frame_id += 1
        continue
 
    if frame_id % SEG_EVERY == 0:
        results = seg_model.predict(frame, imgsz=IMG_SIZE, verbose=False)
        r = results[0]
        regions = []
        if r.masks is not None:
            for mask in r.masks.data.cpu().numpy():
                binary  = (mask > 0).astype(np.uint8)
                labeled = label(binary)
                for region in regionprops(labeled):
                    if 30 <= region.area <= 3000:
                        regions.append([
                            region.centroid[1], region.centroid[0],
                            region.area, region.major_axis_length,
                            region.minor_axis_length, region.eccentricity,
                            region.solidity, region.convex_area, region.perimeter
                        ])
        last_regions = regions
    else:
        regions = last_regions or []
 
    if regions:
        region_xy = np.array([[r[0], r[1]] for r in regions])
        tree = cKDTree(region_xy)
 
        for _, row in frame_tracks.iterrows():
            cx  = int(row["X"] + row["Width"] / 2)
            cy  = int(row["Y"] + row["Height"] / 2)
            tid = row["ID"]
            shape_feats = [np.nan] * 9
            dist, idx = tree.query([cx, cy])
            if dist < 50:
                reg   = regions[idx]
                area  = reg[2]; major = reg[3]
                minor = reg[4]; per   = reg[8]
                shape_feats = [
                    area, major, minor,
                    major/minor if minor > 0 else 0,
                    reg[5], reg[6], reg[7],
                    (4*np.pi*area)/(per**2) if per > 0 else 0, per
                ]
            morph_features_list.append([tid, *shape_feats])
    else:
        for _, row in frame_tracks.iterrows():
            morph_features_list.append([row["ID"], *[np.nan]*9])
 
    frame_id += 1
 
cap.release()
 
# ====================================
# MORPHOLOGY PROCESSING
# ====================================
morph_cols = ["ID","Area","MajorAxis","MinorAxis","AspectRatio",
              "Eccentricity","Solidity","ConvexArea","Circularity","Perimeter"]
morph_df = pd.DataFrame(morph_features_list, columns=morph_cols)
morph_df = morph_df.dropna(subset=morph_cols[1:])
 
def enrich_morph(row):
    area, major, minor = row["Area"], row["MajorAxis"], row["MinorAxis"]
    convex, per = row["ConvexArea"], row["Perimeter"]
    if major == 0: return pd.Series([np.nan]*4)
    return pd.Series([
        4*area / (np.pi*major**2),
        4*np.pi*area / (per**2) if per > 0 else np.nan,
        minor / major,
        convex / area
    ])
 
morph_df[["Roundness","FormFactor","Elongation","Convexity"]] = morph_df.apply(enrich_morph, axis=1)
morph_df = morph_df.groupby("ID").mean().reset_index()
 
morph_feature_cols = ["Area","MajorAxis","MinorAxis","AspectRatio","Eccentricity",
                      "Solidity","ConvexArea","Circularity","Roundness",
                      "FormFactor","Elongation","Convexity"]
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(morph_df[morph_feature_cols], morph_df["Roundness"])
top_features = pd.Series(rf.feature_importances_,
                          index=morph_feature_cols).nlargest(5).index.tolist()
 
morph_scaler = MinMaxScaler()
morph_scaled_vals = morph_scaler.fit_transform(morph_df[top_features])
morph_scaled_df = pd.DataFrame(morph_scaled_vals, columns=top_features)
morph_scaled_df["ID"] = morph_df["ID"].values
 
for f in ["AspectRatio","Eccentricity","Elongation"]:
    if f in top_features:
        morph_scaled_df[f] = -morph_scaled_df[f]
 
morph_scaled_df["morph_score"] = morph_scaled_df[top_features].sum(axis=1)
best_morph_df = morph_scaled_df.sort_values("morph_score", ascending=False).reset_index(drop=True)
 
joblib.dump(morph_scaler, "morph_scaler.save")
with open("selected_features.json", "w") as f:
    json.dump({"motion": ["mean_speed","straightness","VCL","VSL","LIN"],
               "morph": top_features}, f, indent=2)
 
# ====================================
# COMBINED SCORE → BEST SPERM
# ====================================
merged_df = pd.merge(
    best_morph_df[["ID","morph_score"]],
    best_motion_df[["ID","motion_score"]],
    on="ID", how="inner"
)
combined_scaler = MinMaxScaler()
merged_df[["morph_s","motion_s"]] = combined_scaler.fit_transform(
    merged_df[["morph_score","motion_score"]])
merged_df["combined_score"] = 0.5*merged_df["morph_s"] + 0.5*merged_df["motion_s"]
best_sperm_df = merged_df.sort_values("combined_score", ascending=False).reset_index(drop=True)
chosen_id = int(best_sperm_df.iloc[0]["ID"])
 
# ====================================
# PREDICTION INPUT
# ====================================
cap_tmp  = cv2.VideoCapture(output_video_path)
fps_out  = cap_tmp.get(cv2.CAP_PROP_FPS)
cap_tmp.release()
 
TIME_SCALE = 1.666
sec = float(input("Enter seconds of prediction: "))
adjusted_sec = sec * TIME_SCALE
future_frames = int(adjusted_sec * fps_out)
 
# ====================================
# KALMAN FILTER
# ====================================
class KalmanFilter2D:
    def __init__(self, dt=1):
        self.dt = dt
        self.A = np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]])
        self.H = np.array([[1,0,0,0],[0,1,0,0]])
        self.Q = np.eye(4) * 0.01
        self.R = np.eye(2) * 1
        self.P = np.eye(4)
        self.x = np.zeros((4,1))
 
    def initialize(self, x, y):
        self.x = np.array([[x],[y],[0],[0]])
 
    def predict(self):
        self.x = self.A @ self.x
        self.P = self.A @ self.P @ self.A.T + self.Q
        return self.x[:2].flatten()
 
    def update(self, measurement):
        z = np.array([[measurement[0]],[measurement[1]]])
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
 
track = cleaned[cleaned["ID"] == chosen_id].sort_values("Frame")
kf    = KalmanFilter2D(dt=1)
kf.initialize(track.iloc[0]["X"], track.iloc[0]["Y"])
for _, row in track.iterrows():
    kf.predict()
    kf.update([row["X"], row["Y"]])
 
future_preds = [kf.predict() for _ in range(future_frames)]
 
# ====================================
# LSTM PREDICTION - MULTI-STEP (FIXED)
# ====================================
SEQUENCE_LENGTH = 10
PREDICT_AFTER   = 5
FEATURES        = ["X", "Y"]
 
lstm_model = load_model("motion_lstm.h5", compile=False)
xy_scaler  = joblib.load("xy_scaler.save")
 
track_data = cleaned[cleaned["ID"] == chosen_id].sort_values("Frame").reset_index(drop=True)
xy_scaled  = xy_scaler.transform(track_data[FEATURES])
 
MAX_SEC = 15
max_future_frames = int(MAX_SEC * fps_out)
max_steps = max(1, round(max_future_frames / PREDICT_AFTER))
 
steps = max(1, max_steps - round(future_frames / PREDICT_AFTER) + 1)
 
current_seq       = xy_scaled[-SEQUENCE_LENGTH:].copy()
lstm_future_preds = []
 
for step in range(steps):
    input_seq   = current_seq.reshape(1, SEQUENCE_LENGTH, len(FEATURES))
    pred_scaled = lstm_model.predict(input_seq, verbose=0)
    lstm_future_preds.append(pred_scaled[0])
 
    new_points  = np.tile(pred_scaled[0], (PREDICT_AFTER, 1))
    current_seq = np.vstack([current_seq[PREDICT_AFTER:], new_points])
 
final_scaled = lstm_future_preds[-1].reshape(1, 2)
final_pred   = xy_scaler.inverse_transform(
    pd.DataFrame(final_scaled, columns=FEATURES)
)
 
final_pred_x = int(np.clip(final_pred[0][0], 0, width))
final_pred_y = int(np.clip(final_pred[0][1], 0, height))
 
# =========================
# CONTINUE AFTER SATURATION
# =========================
last_dx = track["X"].diff().iloc[-5:].mean()
last_dy = track["Y"].diff().iloc[-5:].mean()
 
extra_steps = max(0, int(sec - 8))
 
pred_x = final_pred_x + extra_steps * last_dx * 10
pred_y = final_pred_y + extra_steps * last_dy * 10
 
pred_x = int(np.clip(pred_x, 0, width))
pred_y = int(np.clip(pred_y, 0, height))
 
# ====================================
# VALIDATION - POSITION CHECK AT PREDICTED TIME
# ====================================
VALIDATION_BOX_SIZE = 40   
DISPLAY_BOX_SIZE    = 20   
CONTRAST_THRESHOLD  = 8.0  # grayscale std threshold
 
VID_STRIDE = 2
predicted_frame_idx = int((sec * fps_out) / VID_STRIDE)
 
cap_val = cv2.VideoCapture(output_video_path)
total_frames_val = int(cap_val.get(cv2.CAP_PROP_FRAME_COUNT))
predicted_frame_idx = min(predicted_frame_idx, total_frames_val - 1)
 
cap_val.set(cv2.CAP_PROP_POS_FRAMES, predicted_frame_idx)
ret_val, val_frame = cap_val.read()
cap_val.release()
 
sperm_detected_at_pred = False
box_color = (0, 0, 255)  # default red
contrast  = 0.0
 
if ret_val:
    
    x1_c = max(0, pred_x - VALIDATION_BOX_SIZE)
    y1_c = max(0, pred_y - VALIDATION_BOX_SIZE)
    x2_c = min(width,  pred_x + VALIDATION_BOX_SIZE)
    y2_c = min(height, pred_y + VALIDATION_BOX_SIZE)
 
    roi      = val_frame[y1_c:y2_c, x1_c:x2_c]
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    contrast = float(np.std(gray_roi))
 
    print(f"\n[Validation] Frame {predicted_frame_idx} | Contrast (std) = {contrast:.2f}")
 
    if contrast >= CONTRAST_THRESHOLD:
        sperm_detected_at_pred = True
        box_color = (0, 255, 255)   # Yellow → sperm present
        print("[Validation] Sperm DETECTED at predicted position")
    else:
        box_color = (0, 0, 255)     # Red → not found / frozen
        print("[Validation] Sperm NOT detected (low contrast / frozen)")
 
    val_snapshot = val_frame.copy()
    x1_d = max(0, pred_x - DISPLAY_BOX_SIZE)
    y1_d = max(0, pred_y - DISPLAY_BOX_SIZE)
    x2_d = min(width,  pred_x + DISPLAY_BOX_SIZE)
    y2_d = min(height, pred_y + DISPLAY_BOX_SIZE)
 
    cv2.rectangle(val_snapshot, (x1_d, y1_d), (x2_d, y2_d), box_color, 2)
    label_text  = f"Predicted @{sec}s | Contrast={contrast:.1f}"
    status_text = "DETECTED" if sperm_detected_at_pred else "NOT FOUND"
    cv2.putText(val_snapshot, label_text,
                (x1_d, max(y1_d - 20, 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1)
    cv2.putText(val_snapshot, status_text,
                (x1_d, max(y1_d - 5, 25)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)
    cv2.imwrite("validation_frame.jpg", val_snapshot)
    print(f"[Validation] Snapshot saved → validation_frame.jpg")
 
# ====================================
# OVERLAY VIDEO (with validation box)
# ====================================
cap = cv2.VideoCapture(output_video_path)
w2  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h2  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fp2 = int(cap.get(cv2.CAP_PROP_FPS))
 
out = cv2.VideoWriter(output_overlay_path,
                      cv2.VideoWriter_fourcc(*"mp4v"), fp2, (w2, h2))
 
track_frames = track["Frame"].values
track_X      = track["X"].values
track_Y      = track["Y"].values
 
BOX_DISPLAY_FRAMES = int(1.5 * fp2)
box_end_frame = predicted_frame_idx + BOX_DISPLAY_FRAMES
 
for frame_idx in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
    ret, frame = cap.read()
    if not ret:
        break
 
    # Draw tracked trajectory + prediction line
    if frame_idx in track_frames:
        i = np.where(track_frames == frame_idx)[0][0]
        x, y = int(track_X[i]), int(track_Y[i])
        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)          # tracked (green)
        cv2.circle(frame, (pred_x, pred_y), 7, (255, 0, 0), 2) # predicted (blue)
        cv2.line(frame, (x, y), (pred_x, pred_y), (255, 0, 0), 1)
 
    if predicted_frame_idx <= frame_idx < box_end_frame and ret_val:
        x1_d = max(0, pred_x - DISPLAY_BOX_SIZE)
        y1_d = max(0, pred_y - DISPLAY_BOX_SIZE)
        x2_d = min(width,  pred_x + DISPLAY_BOX_SIZE)
        y2_d = min(height, pred_y + DISPLAY_BOX_SIZE)
 
        cv2.rectangle(frame, (x1_d, y1_d), (x2_d, y2_d), box_color, 2)
 
        status_text = "DETECTED" if sperm_detected_at_pred else "NOT FOUND"
        cv2.putText(frame, status_text,
                    (x1_d, max(y1_d - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color, 1)
 
    out.write(frame)
 
cap.release()
out.release()
 
print(f"\nBest ID       : {chosen_id}")
print(f"Overlay video : {output_overlay_path}")
 
# ====================================
# COORDINATES OUTPUT
# ====================================
coords = {
    "origin": "top-left (0,0)",
    "unit": "pixels",
    "predicted_seconds": sec,
    "lstm_predicted_position": {
        "x": round(pred_x, 2),
        "y": round(pred_y, 2)
    },
    "validation": {
        "frame_checked": predicted_frame_idx,
        "contrast_std": round(contrast, 2) if ret_val else None,
        "threshold": CONTRAST_THRESHOLD,
        "sperm_detected": sperm_detected_at_pred
    }
}
 
print("\n========== PREDICTED COORDINATES ==========")
print(f"Origin  : {coords['origin']}")
print(f"Unit    : {coords['unit']}")
print(f"After   : {sec} second(s)")
print(f"Pred    : X={coords['lstm_predicted_position']['x']}, Y={coords['lstm_predicted_position']['y']}")
print(f"Validation → Contrast={coords['validation']['contrast_std']} | Detected={coords['validation']['sperm_detected']}")
print("============================================\n")
 
output_coords_path = "predicted_coordinates.json"
with open(output_coords_path, "w") as f:
    json.dump(coords, f, indent=2)
print(f"Coordinates saved to: {output_coords_path}")
 
# ====================================
# DISPLAY VIDEO
# ====================================
def play_video(video_path, window_name):
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow(window_name, frame)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
 
play_video(output_overlay_path, "Prediction Overlay")