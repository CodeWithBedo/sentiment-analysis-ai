"""
Quick Sentiment Analysis Training
"""

from sentiment_analyzer import SentimentAnalyzer

def quick_train():
    print("Quick sentiment analysis training...")
    
    analyzer = SentimentAnalyzer()
    x_train, y_train, x_test, y_test = analyzer.load_data()
    
    # Build and train quickly
    analyzer.build_model()
    analyzer.model.fit(x_train, y_train, 
                      epochs=5, 
                      batch_size=512,
                      validation_data=(x_test, y_test),
                      verbose=1)
    
    # Quick evaluation
    test_loss, test_accuracy = analyzer.model.evaluate(x_test, y_test, verbose=0)
    print(f"Quick Training Accuracy: {test_accuracy:.4f}")
    
    analyzer.save_model('quick_sentiment_model.h5')
    return analyzer

if __name__ == "__main__":
    quick_train()