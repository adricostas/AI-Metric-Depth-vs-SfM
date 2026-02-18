import cv2
import os
import numpy as np

class FrameExtractor:
    def __init__(self, max_frames=1000, motion_threshold=20.0):
        self.max_frames = max_frames
        self.motion_threshold = motion_threshold
        self.keyframes = []
        # Relaxed Shi-Tomasi parameters to find more features in difficult areas
        self.feature_params = dict(
            maxCorners=500,    # Increased from 200
            qualityLevel=0.01, # Lowered from 0.3 to detect weaker corners
            minDistance=7,
            blockSize=7
        )

    def _get_motion(self, frame1, frame2):
        """
        Calculates motion between frames
        """
        # Convert to gray and apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        # to boost features in dark or low-contrast areas.
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray1 = clahe.apply(gray1)
        gray2 = clahe.apply(gray2)

        p0 = cv2.goodFeaturesToTrack(gray1, **self.feature_params)
        
        # If still no features, try to detect anything (even weak points)
        if p0 is None:
            return 0

        p1, st, err = cv2.calcOpticalFlowPyrLK(gray1, gray2, p0, None)

        if p1 is None:
            return 0

        good_new = p1[st == 1]
        good_old = p0[st == 1]

        # Lowered the minimum points to 5 to avoid getting stuck
        if len(good_new) < 5:
            return 0

        distances = np.linalg.norm(good_new - good_old, axis=1)
        return np.mean(distances)

    def load_and_filter(self, video_path):
        """
        Processes the video and saves a frame only if it has moved 
        significantly from the last saved keyframe.
        """
        cap = cv2.VideoCapture(video_path)
        ret, first_frame = cap.read()
        if not ret:
            print("[ERROR] Could not read video file.")
            return []
        i=1
       
        # Save the first frame as the initial keyframe
        self.keyframes.append(first_frame)
        
        while cap.isOpened() and len(self.keyframes) < self.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            i = i + 1
           
            # Compare current frame with the LAST saved keyframe in the array
            motion = self._get_motion(self.keyframes[-1], frame)
           
            # If motion exceeds threshold, it becomes the new reference keyframe
            if motion > self.motion_threshold:
                self.keyframes.append(frame)           
            
                
        cap.release()
        print(f"[INFO] Selection complete: {len(self.keyframes)} keyframes selected.")
        return self.keyframes
    
    def save_for_colmap(self, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        for i, frame in enumerate(self.keyframes):
            cv2.imwrite(os.path.join(output_dir, f"frame_{i:03d}.jpg"), frame)