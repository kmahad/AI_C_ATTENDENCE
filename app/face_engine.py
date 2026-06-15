import os
import urllib.request
import cv2
import numpy as np

# Model URLs
YUNET_URL = "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"

class FaceEngine:
    def __init__(self, models_dir="app/models", detection_threshold=0.6, recognition_threshold=0.363):
        self.models_dir = os.path.abspath(models_dir)
        self.detection_threshold = detection_threshold
        self.recognition_threshold = recognition_threshold
        
        self.detector_path = os.path.join(self.models_dir, "face_detection_yunet_2023mar.onnx")
        self.recognizer_path = os.path.join(self.models_dir, "face_recognition_sface_2021dec.onnx")
        
        os.makedirs(self.models_dir, exist_ok=True)
        
        self.detector = None
        self.recognizer = None
        self._initialize()

    def _initialize(self):
        """Ensure models exist and initialize OpenCV DNN models."""
        try:
            self.ensure_models_downloaded()
            
            # Create Face Detector (YuNet)
            # Default input size (320, 320), will be updated dynamically on frame processing
            self.detector = cv2.FaceDetectorYN.create(
                model=self.detector_path,
                config="",
                input_size=(320, 320),
                score_threshold=self.detection_threshold,
                nms_threshold=0.3,
                top_k=50
            )
            
            # Create Face Recognizer (SFace)
            self.recognizer = cv2.FaceRecognizerSF.create(
                model=self.recognizer_path,
                config=""
            )
            print("AI Face Engine initialized successfully.")
        except Exception as e:
            print(f"Error initializing Face Engine: {e}")

    def ensure_models_downloaded(self):
        """Downloads the YuNet and SFace model files if they are not already present."""
        for name, url, path in [
            ("YuNet Detector", YUNET_URL, self.detector_path),
            ("SFace Recognizer", SFACE_URL, self.recognizer_path)
        ]:
            if not os.path.exists(path):
                print(f"Downloading {name} model from {url}...")
                try:
                    urllib.request.urlretrieve(url, path)
                    print(f"Successfully downloaded {name} to {path}")
                except Exception as e:
                    print(f"Failed to download {name} from {url}: {e}")
                    raise RuntimeError(f"Could not download AI model {name}. Please check internet connection.")

    def detect_faces(self, frame):
        """
        Detects faces in the given frame.
        Returns:
            retval: True if detection succeeded
            faces: numpy array of detected faces with bounding boxes and landmarks
        """
        if self.detector is None:
            return False, []
            
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        retval, faces = self.detector.detect(frame)
        return retval, faces if faces is not None else []

    def get_embedding(self, frame, face_info):
        """
        Aligns a face and extracts its 128-dimensional embedding.
        Args:
            frame: raw input BGR frame
            face_info: a single row/face returned by detect_faces
        Returns:
            numpy array: 128-dimensional feature vector, or None on failure
        """
        if self.recognizer is None:
            return None
        try:
            aligned_face = self.recognizer.alignCrop(frame, face_info)
            feature = self.recognizer.feature(aligned_face)
            return feature[0] # Returns shape (128,)
        except Exception as e:
            print(f"Error extracting face embedding: {e}")
            return None

    def compare_embeddings(self, embedding1, embedding2):
        """
        Compares two face embeddings using cosine similarity.
        Returns:
            score: cosine similarity score (typically -1.0 to 1.0)
            is_match: True if score exceeds recognition threshold
        """
        if self.recognizer is None:
            return 0.0, False
            
        # Reshape to (1, 128) for opencv match function
        feat1 = np.expand_dims(np.array(embedding1, dtype=np.float32), axis=0)
        feat2 = np.expand_dims(np.array(embedding2, dtype=np.float32), axis=0)
        
        try:
            score = self.recognizer.match(feat1, feat2, cv2.FaceRecognizerSF_FR_COSINE)
            is_match = score >= self.recognition_threshold
            return float(score), is_match
        except Exception as e:
            print(f"Error matching embeddings: {e}")
            return 0.0, False
