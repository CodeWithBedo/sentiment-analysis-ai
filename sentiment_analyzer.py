"""
Sentiment Analysis Project - IMDB Movie Reviews
Classify movie reviews as positive or negative
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import os

print("Starting Sentiment Analysis Project...")

# Create results directory
os.makedirs('results', exist_ok=True)

class SentimentAnalyzer:
    def __init__(self):
        self.model = None
        self.history = None
        self.word_index = None
        self.vocab_size = 10000
        self.max_length = 200
        
    def load_data(self):
        """Load IMDB movie reviews dataset"""
        print("Loading IMDB dataset...")
        
        # Load the dataset
        (x_train, y_train), (x_test, y_test) = keras.datasets.imdb.load_data(
            num_words=self.vocab_size
        )
        
        # Get word index for decoding
        self.word_index = keras.datasets.imdb.get_word_index()
        
        # Pad sequences to same length
        x_train = keras.preprocessing.sequence.pad_sequences(x_train, maxlen=self.max_length)
        x_test = keras.preprocessing.sequence.pad_sequences(x_test, maxlen=self.max_length)
        
        print(f"Training samples: {len(x_train)}")
        print(f"Test samples: {len(x_test)}")
        print(f"Positive reviews: {np.sum(y_train)}")
        print(f"Negative reviews: {len(y_train) - np.sum(y_train)}")
        
        return x_train, y_train, x_test, y_test
    
    def decode_review(self, encoded_review):
        """Decode encoded review back to text"""
        reverse_word_index = {value: key for key, value in self.word_index.items()}
        return ' '.join([reverse_word_index.get(i - 3, '?') for i in encoded_review if i >= 3])
    
    def explore_data(self, x_train, y_train, num_samples=5):
        """Explore and display sample reviews"""
        print("Exploring sample reviews...")
        
        for i in range(num_samples):
            review_text = self.decode_review(x_train[i])
            sentiment = "Positive" if y_train[i] == 1 else "Negative"
            print(f"\nSample {i+1} ({sentiment}):")
            print(f"{review_text[:200]}...")
    
    def build_model(self):
        """Build the sentiment analysis model"""
        print("Building model...")
        
        model = keras.Sequential([
            # Embedding layer for word vectors
            keras.layers.Embedding(self.vocab_size, 32, input_length=self.max_length),
            
            # Global pooling and dense layers
            keras.layers.GlobalAveragePooling1D(),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(1, activation='sigmoid')  # Binary classification
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def train_model(self, x_train, y_train, x_test, y_test):
        """Train the sentiment analysis model"""
        print("Starting training...")
        
        # Callbacks for better training
        callbacks = [
            keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2)
        ]
        
        self.history = self.model.fit(
            x_train, y_train,
            epochs=15,
            batch_size=512,
            validation_data=(x_test, y_test),
            callbacks=callbacks,
            verbose=1
        )
        
        print("Training completed!")
    
    def evaluate_model(self, x_test, y_test):
        """Evaluate model performance"""
        print("Evaluating model...")
        
        test_loss, test_accuracy = self.model.evaluate(x_test, y_test, verbose=0)
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test Loss: {test_loss:.4f}")
        
        # Predictions and classification report
        predictions = self.model.predict(x_test)
        predicted_classes = (predictions > 0.5).astype("int32")
        
        print("\nClassification Report:")
        print(classification_report(y_test, predicted_classes, 
                                  target_names=['Negative', 'Positive']))
        
        return test_accuracy, predictions
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history found!")
            return
        
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.history.history['accuracy'], label='Training Accuracy')
        plt.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)
        
        plt.subplot(1, 2, 2)
        plt.plot(self.history.history['loss'], label='Training Loss')
        plt.plot(self.history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('results/training_history.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Training history saved to results/training_history.png")
    
    def test_predictions(self, x_test, y_test, num_samples=8):
        """Test model on sample reviews"""
        print("Testing predictions on sample reviews...")
        
        indices = np.random.choice(len(x_test), num_samples, replace=False)
        
        plt.figure(figsize=(12, 10))
        for i, idx in enumerate(indices):
            plt.subplot(4, 2, i+1)
            
            # Get prediction
            prediction = self.model.predict(x_test[idx:idx+1], verbose=0)
            predicted_sentiment = "Positive" if prediction[0][0] > 0.5 else "Negative"
            confidence = prediction[0][0] if prediction[0][0] > 0.5 else 1 - prediction[0][0]
            true_sentiment = "Positive" if y_test[idx] == 1 else "Negative"
            
            # Decode review
            review_text = self.decode_review(x_test[idx])
            review_preview = review_text[:100] + "..." if len(review_text) > 100 else review_text
            
            # Plot
            color = 'green' if predicted_sentiment == true_sentiment else 'red'
            plt.text(0.1, 0.5, f'Review: {review_preview}\n'
                     f'Predicted: {predicted_sentiment} (Conf: {confidence:.2f})\n'
                     f'Actual: {true_sentiment}', 
                     fontsize=10, color=color, transform=plt.gca().transAxes)
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('results/predictions_samples.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Prediction samples saved to results/predictions_samples.png")
    
    def save_model(self, filename='sentiment_model.h5'):
        """Save trained model"""
        self.model.save(f'results/{filename}')
        print(f"Model saved as: results/{filename}")
    
    def analyze_custom_text(self, text):
        """Analyze custom text input"""
        if self.model is None:
            print("Model not trained yet!")
            return
        
        # Simple tokenization (in real project, use proper preprocessing)
        words = text.lower().split()
        encoded = [self.word_index.get(word, 2) + 3 for word in words if self.word_index.get(word, 2) + 3 < self.vocab_size]
        encoded = keras.preprocessing.sequence.pad_sequences([encoded], maxlen=self.max_length)
        
        prediction = self.model.predict(encoded, verbose=0)
        sentiment = "Positive" if prediction[0][0] > 0.5 else "Negative"
        confidence = prediction[0][0] if prediction[0][0] > 0.5 else 1 - prediction[0][0]
        
        print(f"Text: '{text}'")
        print(f"Sentiment: {sentiment} (Confidence: {confidence:.2f})")
        return sentiment, confidence

def main():
    """Main function to run the sentiment analysis project"""
    print("=" * 60)
    print("SENTIMENT ANALYSIS PROJECT - IMDB MOVIE REVIEWS")
    print("=" * 60)
    
    # Create analyzer
    analyzer = SentimentAnalyzer()
    
    # Load data
    x_train, y_train, x_test, y_test = analyzer.load_data()
    
    # Explore data
    analyzer.explore_data(x_train, y_train)
    
    # Build model
    model = analyzer.build_model()
    model.summary()
    
    # Train model
    analyzer.train_model(x_train, y_train, x_test, y_test)
    
    # Evaluate model
    accuracy, predictions = analyzer.evaluate_model(x_test, y_test)
    
    # Plot results
    analyzer.plot_training_history()
    
    # Test predictions
    analyzer.test_predictions(x_test, y_test)
    
    # Save model
    analyzer.save_model()
    
    # Test custom examples
    print("\nTesting custom examples:")
    test_texts = [
        "This movie was absolutely fantastic and I loved every moment of it",
        "Terrible acting and boring story, would not recommend",
        "It was okay, nothing special but not bad either"
    ]
    
    for text in test_texts:
        analyzer.analyze_custom_text(text)
        print()
    
    print("=" * 60)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print(f"Final Test Accuracy: {accuracy:.4f}")
    print("Check the 'results' folder for all output files")
    print("=" * 60)

if __name__ == "__main__":
    main()