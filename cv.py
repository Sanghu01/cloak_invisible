import cv2
import numpy as np
from sklearn.cluster import KMeans

# ---------- Utility ----------
def nothing(x): pass

def create_hsv_ui(window='Controls'):
    cv2.namedWindow(window)
    cv2.createTrackbar('H_low', window, 0, 179, nothing)
    cv2.createTrackbar('S_low', window, 0, 255, nothing)
    cv2.createTrackbar('V_low', window, 0, 255, nothing)
    cv2.createTrackbar('H_high', window, 179, 179, nothing)
    cv2.createTrackbar('S_high', window, 70, 255, nothing)
    cv2.createTrackbar('V_high', window, 70, 255, nothing)
    # Sensible defaults for "black" range
    cv2.setTrackbarPos('H_low', window, 0)
    cv2.setTrackbarPos('S_low', window, 0)
    cv2.setTrackbarPos('V_low', window, 0)
    cv2.setTrackbarPos('H_high', window, 179)
    cv2.setTrackbarPos('S_high', window, 80)
    cv2.setTrackbarPos('V_high', window, 60)

def get_hsv_range(window='Controls'):
    hL = cv2.getTrackbarPos('H_low', window)
    sL = cv2.getTrackbarPos('S_low', window)
    vL = cv2.getTrackbarPos('V_low', window)
    hH = cv2.getTrackbarPos('H_high', window)
    sH = cv2.getTrackbarPos('S_high', window)
    vH = cv2.getTrackbarPos('V_high', window)
    return (np.array([hL, sL, vL]), np.array([hH, sH, vH]))

def kmeans_dark_mask(frame_bgr, k=3, sample_step=4, value_threshold=70):
    """
    Unsupervised 'ML' approach:
    - Downsample pixels
    - KMeans clusters on HSV
    - Choose cluster with lowest mean V (brightness) as 'black'
    - Return mask for that cluster, refined with morphology
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    small = hsv[::sample_step, ::sample_step, :].reshape(-1, 3).astype(np.float32)

    # KMeans
    km = KMeans(n_clusters=k, n_init=5, random_state=0)
    labels = km.fit_predict(small)
    centers = km.cluster_centers_  # shape (k, 3) in HSV space

    # Darkest center = min V
    darkest_idx = int(np.argmin(centers[:, 2]))
    # Map labels back to full size using nearest indices
    label_img = labels.reshape(hsv[::sample_step, ::sample_step, 0].shape)
    mask_small = (label_img == darkest_idx).astype(np.uint8) * 255
    # Resize back to full res
    mask = cv2.resize(mask_small, (hsv.shape[1], hsv.shape[0]), interpolation=cv2.INTER_NEAREST)

    # Extra guard: remove pixels that aren't actually "dark"
    v_channel = hsv[:, :, 2]
    mask[v_channel > value_threshold] = 0

    # Clean up
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=1)
    mask = cv2.GaussianBlur(mask, (9, 9), 0)
    return mask

# ---------- Main ----------
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam.")
        return

    cv2.namedWindow("Invisibility Cloak")
    create_hsv_ui()
    background = None
    use_kmeans = True
    info = (
        "Keys: b=Capture BG, m=Toggle ML/HSV, c=Calibrate (ML), s=Save HSV, q=Quit\n"
        "Tip: Stand aside and press 'b' to capture clean background."
    )
    print(info)

    # Optional: warm-up camera
    for _ in range(20):
        cap.read()

    saved_hsv = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        # If we have no background, show instruction
        if background is None:
            display = frame.copy()
            cv2.putText(display, "Press 'b' to capture background", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imshow("Invisibility Cloak", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('b'):
                background = frame.copy()
                print("✅ Background captured.")
            elif key == ord('q'):
                break
            continue

        if use_kmeans:
            # ML-ish adaptive mask
            mask = kmeans_dark_mask(frame, k=3, sample_step=4, value_threshold=70)
        else:
            # Classical HSV range for black
            lower, upper = get_hsv_range()
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, lower, upper)
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
            mask = cv2.dilate(mask, kernel, iterations=1)
            mask = cv2.GaussianBlur(mask, (9, 9), 0)

        # Invisibility effect: replace cloak area with background
        mask_inv = cv2.bitwise_not(mask)
        cloak_area = cv2.bitwise_and(background, background, mask=mask)
        non_cloak_area = cv2.bitwise_and(frame, frame, mask=mask_inv)
        final = cv2.addWeighted(cloak_area, 1, non_cloak_area, 1, 0)

        # HUD
        mode_text = "Mode: ML (KMeans)" if use_kmeans else "Mode: HSV Threshold"
        cv2.putText(final, mode_text + " | b=BG  m=Mode  c=Calib  s=SaveHSV  q=Quit",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)

        cv2.imshow("Invisibility Cloak", final)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('b'):
            background = frame.copy()
            print("✅ Background recaptured.")
        elif key == ord('m'):
            use_kmeans = not use_kmeans
            print("🔁 Toggled mode ->", "ML (KMeans)" if use_kmeans else "HSV")
        elif key == ord('c'):
            # For ML: re-run once to adapt (nothing to store; kmeans adapts each frame)
            print("🎯 Calibrated on current frame (ML will adapt automatically).")
        elif key == ord('s'):
            # Save current HSV range
            saved_hsv = get_hsv_range()
            print("💾 HSV saved:", saved_hsv)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
