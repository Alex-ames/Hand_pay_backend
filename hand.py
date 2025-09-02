
import cv2
import numpy as np
import sqlite3
import hashlib
import re
import time
from datetime import datetime
from typing import Dict, Optional, Tuple
import mediapipe as mp
from dataclasses import dataclass
from decimal import Decimal
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class User:
    user_id: str
    hand_signature: str
    balance: Decimal
    created_at: datetime
    is_active: bool = True

@dataclass
class Transaction:
    transaction_id: str
    sender_id: str
    recipient_id: str
    amount: Decimal
    currency: str
    timestamp: datetime
    status: str

class DatabaseManager:
    """Manages SQLite database operations for users and transactions"""
    
    def __init__(self, db_path: str = "payment_system.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize database tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Users table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                hand_signature TEXT UNIQUE NOT NULL,
                balance DECIMAL(10,2) DEFAULT 0.00,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                is_active BOOLEAN DEFAULT 1
            )
        ''')
        
        # Transactions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS transactions (
                transaction_id TEXT PRIMARY KEY,
                sender_id TEXT,
                recipient_id TEXT,
                amount DECIMAL(10,2),
                currency TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                status TEXT,
                FOREIGN KEY (sender_id) REFERENCES users (user_id),
                FOREIGN KEY (recipient_id) REFERENCES users (user_id)
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def create_user(self, user_id: str, hand_signature: str, initial_balance: Decimal = Decimal('0.00')) -> bool:
        """Create a new user account"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO users (user_id, hand_signature, balance)
                VALUES (?, ?, ?)
            ''', (user_id, hand_signature, float(initial_balance)))
            
            conn.commit()
            conn.close()
            return True
        except sqlite3.IntegrityError:
            logger.error("User already exists or hand signature is duplicate")
            return False
    
    def get_user_by_hand_signature(self, hand_signature: str) -> Optional[User]:
        """Retrieve user by hand signature"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT user_id, hand_signature, balance, created_at, is_active
            FROM users WHERE hand_signature = ? AND is_active = 1
        ''', (hand_signature,))
        
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return User(
                user_id=result[0],
                hand_signature=result[1],
                balance=Decimal(str(result[2])),
                created_at=datetime.fromisoformat(result[3]),
                is_active=bool(result[4])
            )
        return None
    
    def update_balance(self, user_id: str, new_balance: Decimal) -> bool:
        """Update user balance"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                UPDATE users SET balance = ? WHERE user_id = ?
            ''', (float(new_balance), user_id))
            
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            logger.error(f"Error updating balance: {e}")
            return False
    
    def create_transaction(self, transaction: Transaction) -> bool:
        """Create a new transaction record"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO transactions (transaction_id, sender_id, recipient_id, amount, currency, status)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (transaction.transaction_id, transaction.sender_id, transaction.recipient_id,
                  float(transaction.amount), transaction.currency, transaction.status))
            
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            logger.error(f"Error creating transaction: {e}")
            return False

class HandDetector:
    """Handles hand detection and feature extraction using MediaPipe"""
    
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
    
    def extract_hand_features(self, image: np.ndarray) -> Optional[str]:
        """Extract hand landmarks and create a unique signature"""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_image)
        
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Extract landmark coordinates
            landmarks = []
            for landmark in hand_landmarks.landmark:
                landmarks.extend([landmark.x, landmark.y, landmark.z])
            
            # Create signature by normalizing and hashing landmarks
            landmarks_array = np.array(landmarks)
            # Normalize relative to wrist (landmark 0)
            wrist = landmarks_array[:3]
            normalized_landmarks = landmarks_array - np.tile(wrist, len(landmarks_array) // 3)
            
            # Create hash signature
            signature = hashlib.sha256(str(normalized_landmarks.round(3)).encode()).hexdigest()
            return signature
        
        return None
    
    def draw_landmarks(self, image: np.ndarray, landmarks) -> np.ndarray:
        """Draw hand landmarks on image for visualization"""
        if landmarks:
            for hand_landmarks in landmarks:
                self.mp_draw.draw_landmarks(image, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
        return image

class PriceTagScanner:
    """Handles price tag scanning and extraction"""
    
    def __init__(self):
        self.currency_patterns = {
            'USD': r'\$\s*(\d+(?:\.\d{2})?)',
            'EUR': r'€\s*(\d+(?:\.\d{2})?)',
            'GBP': r'£\s*(\d+(?:\.\d{2})?)',
            'UGX': r'UGX\s*(\d+(?:,\d{3})*)',
            'GENERIC': r'(\d+(?:\.\d{2})?)\s*([A-Z]{3})'
        }
    
    def scan_qr_code(self, image: np.ndarray) -> Optional[str]:
        """Detect and decode QR codes"""
        detector = cv2.QRCodeDetector()
        data, vertices_array, _ = detector.detectAndDecode(image)
        
        if data:
            return data
        return None
    
    def extract_price_from_text(self, text: str) -> Optional[Tuple[Decimal, str]]:
        """Extract price and currency from text"""
        text = text.upper()
        
        for currency, pattern in self.currency_patterns.items():
            if currency == 'GENERIC':
                matches = re.findall(pattern, text)
                if matches:
                    amount_str, currency_code = matches[0]
                    try:
                        amount = Decimal(amount_str)
                        return amount, currency_code
                    except:
                        continue
            else:
                matches = re.findall(pattern, text)
                if matches:
                    try:
                        amount = Decimal(matches[0].replace(',', ''))
                        return amount, currency
                    except:
                        continue
        
        return None
    
    def scan_price_tag(self, image: np.ndarray) -> Optional[Tuple[Decimal, str]]:
        """Scan price tag from image using OCR and QR code detection"""
        # Try QR code first
        qr_data = self.scan_qr_code(image)
        if qr_data:
            price_info = self.extract_price_from_text(qr_data)
            if price_info:
                return price_info
        
        # Use OCR as fallback (simplified version - in practice use pytesseract)
        # For this example, we'll simulate OCR with a simple approach
        # In real implementation, integrate pytesseract or similar OCR library
        
        # Convert to grayscale for better text detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # This is a placeholder - implement actual OCR
        # For demo purposes, we'll return a sample price
        logger.info("OCR price extraction - implement with pytesseract in production")
        
        return None

class PaymentProcessor:
    """Main payment processing system"""
    
    def __init__(self, recipient_account: str = "MERCHANT_001"):
        self.db_manager = DatabaseManager()
        self.hand_detector = HandDetector()
        self.price_scanner = PriceTagScanner()
        self.recipient_account = recipient_account
        self.current_session = None
        
        # Create merchant account if it doesn't exist
        merchant_signature = "MERCHANT_HAND_SIGNATURE"
        self.db_manager.create_user(recipient_account, merchant_signature, Decimal('10000.00'))
    
    def register_user(self, user_id: str, hand_image: np.ndarray, initial_balance: Decimal = Decimal('100.00')) -> bool:
        """Register a new user with their hand biometric"""
        hand_signature = self.hand_detector.extract_hand_features(hand_image)
        
        if not hand_signature:
            logger.error("Could not extract hand features")
            return False
        
        success = self.db_manager.create_user(user_id, hand_signature, initial_balance)
        
        if success:
            logger.info(f"User {user_id} registered successfully")
        else:
            logger.error(f"Failed to register user {user_id}")
        
        return success
    
    def authenticate_user(self, hand_image: np.ndarray) -> Optional[User]:
        """Authenticate user by hand scan"""
        hand_signature = self.hand_detector.extract_hand_features(hand_image)
        
        if not hand_signature:
            logger.error("Could not extract hand features for authentication")
            return None
        
        # In production, implement fuzzy matching for hand signatures
        # For now, using exact match
        user = self.db_manager.get_user_by_hand_signature(hand_signature)
        
        if user:
            logger.info(f"User {user.user_id} authenticated successfully")
        else:
            logger.error("Authentication failed - user not found")
        
        return user
    
    def process_payment(self, sender_hand_image: np.ndarray, price_tag_image: np.ndarray) -> Dict:
        """Process complete payment transaction"""
        result = {
            "success": False,
            "message": "",
            "transaction_id": None,
            "amount": None,
            "sender_id": None
        }
        
        try:
            # Step 1: Authenticate sender by hand scan
            sender = self.authenticate_user(sender_hand_image)
            if not sender:
                result["message"] = "Authentication failed"
                return result
            
            # Step 2: Extract price from tag
            price_info = self.price_scanner.scan_price_tag(price_tag_image)
            if not price_info:
                result["message"] = "Could not read price tag"
                return result
            
            amount, currency = price_info
            
            # Step 3: Verify sufficient balance
            if sender.balance < amount:
                result["message"] = "Insufficient balance"
                result["sender_id"] = sender.user_id
                result["amount"] = float(amount)
                return result
            
            # Step 4: Process transaction
            transaction_id = f"TXN_{int(time.time())}_{sender.user_id}"
            
            # Update balances
            new_sender_balance = sender.balance - amount
            
            # Get recipient (merchant)
            recipient = self.db_manager.get_user_by_hand_signature("MERCHANT_HAND_SIGNATURE")
            if not recipient:
                result["message"] = "Recipient account not found"
                return result
            
            new_recipient_balance = recipient.balance + amount
            
            # Create transaction record
            transaction = Transaction(
                transaction_id=transaction_id,
                sender_id=sender.user_id,
                recipient_id=recipient.user_id,
                amount=amount,
                currency=currency,
                timestamp=datetime.now(),
                status="COMPLETED"
            )
            
            # Update database
            if (self.db_manager.update_balance(sender.user_id, new_sender_balance) and
                self.db_manager.update_balance(recipient.user_id, new_recipient_balance) and
                self.db_manager.create_transaction(transaction)):
                
                result.update({
                    "success": True,
                    "message": "Payment processed successfully",
                    "transaction_id": transaction_id,
                    "amount": float(amount),
                    "currency": currency,
                    "sender_id": sender.user_id,
                    "new_balance": float(new_sender_balance)
                })
                
                logger.info(f"Payment processed: {transaction_id}")
            else:
                result["message"] = "Transaction failed - database error"
        
        except Exception as e:
            logger.error(f"Payment processing error: {e}")
            result["message"] = f"Payment processing error: {str(e)}"
        
        return result

class CameraController:
    """Handles camera operations"""
    
    def __init__(self, camera_id: int = 0):
        self.camera_id = camera_id
        self.cap = None
    
    def start_camera(self) -> bool:
        """Start camera capture"""
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            logger.error("Could not open camera")
            return False
        return True
    
    def capture_frame(self) -> Optional[np.ndarray]:
        """Capture a frame from camera"""
        if self.cap:
            ret, frame = self.cap.read()
            if ret:
                return frame
        return None
    
    def release_camera(self):
        """Release camera resources"""
        if self.cap:
            self.cap.release()
            cv2.destroyAllWindows()
    def show_frame(self, frame: np.ndarray):
        """Display a captured frame"""
        if frame is not None:
            cv2.imshow('Camera Frame', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.release_camera()
                cv2.destroyAllWindows()
        else:
            logger.error("No frame to display")
        return frame
    def save_frame(self, frame: np.ndarray, filename: str):
        """Save a captured frame to a file"""
        if frame is not None:
            cv2.imwrite(filename, frame)
            logger.info(f"Frame saved as {filename}")
        else:
            logger.error("No frame to save")
        return filename
    def capture_and_save(self, filename: str) -> Optional[str]:
        """Capture a frame and save it to a file"""
        frame = self.capture_frame()
        if frame is not None:
            return self.save_frame(frame, filename)
        return None
    def stop_camera(self):
        """Stop camera capture and release resources"""
        if self.cap:
            self.cap.release()
            cv2.destroyAllWindows()
            logger.info("Camera stopped and resources released")
        else:
            logger.warning("Camera was not started or already stopped")
        return True

