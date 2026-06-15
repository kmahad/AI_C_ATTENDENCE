import os
import sys
import numpy as np
import cv2

def main():
    print("=== AI Smart Attendance Diagnostics ===")
    print(f"Python Version: {sys.version}")
    print(f"OpenCV Version: {cv2.__version__}")
    
    # 1. Test Import of face_engine
    try:
        from app.face_engine import FaceEngine
        print("[PASS] Successfully imported FaceEngine.")
    except Exception as e:
        print(f"[FAIL] Failed to import FaceEngine: {e}")
        return False

    # 2. Test model download and initialization
    print("\nInitializing FaceEngine (this will download model ONNX files if not present)...")
    try:
        # Create engine pointing to 'app/models' directory
        engine = FaceEngine(models_dir="app/models")
        
        # Verify model files are present on disk
        if os.path.exists(engine.detector_path):
            print(f"[PASS] YuNet detector file exists: {engine.detector_path}")
        else:
            print(f"[FAIL] YuNet detector file is missing.")
            return False
            
        if os.path.exists(engine.recognizer_path):
            print(f"[PASS] SFace recognizer file exists: {engine.recognizer_path}")
        else:
            print(f"[FAIL] SFace recognizer file is missing.")
            return False
            
    except Exception as e:
        print(f"[FAIL] Failed to initialize FaceEngine: {e}")
        return False

    # 3. Test with a blank dummy image
    print("\nTesting FaceEngine with a dummy image...")
    try:
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Put a light rectangle to simulate something
        cv2.rectangle(dummy_frame, (200, 100), (440, 380), (255, 255, 255), -1)
        
        # Detect faces (should find 0 or 1 depending on whether YuNet thinks it's a face)
        success, faces = engine.detect_faces(dummy_frame)
        print(f"[PASS] detect_faces completed. Success: {success}, Faces found: {len(faces)}")
        
        # Test feature matching math
        emb1 = np.ones(128, dtype=np.float32) * 0.1
        emb2 = np.ones(128, dtype=np.float32) * 0.1
        score, is_match = engine.compare_embeddings(emb1, emb2)
        print(f"[PASS] compare_embeddings math test. Score: {score:.4f}, Is Match: {is_match}")
        
    except Exception as e:
        print(f"[FAIL] Failed to process dummy frame: {e}")
        return False
        
    print("\n=======================================")
    print("[ALL PASS] Biometric AI face engine diagnostics passed successfully!")
    return True

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
