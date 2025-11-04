import tkinter as tk
from tkinter import scrolledtext, messagebox, ttk
import re
import math
from collections import defaultdict
import json
import os

class NaiveBayesClassifier:
    def __init__(self):
        self.spam_words = defaultdict(int)
        self.ham_words = defaultdict(int)
        self.spam_count = 0
        self.ham_count = 0
        self.vocabulary = set()
        
    def preprocess(self, text):
        """Convert text to lowercase and extract words"""
        text = text.lower()
        words = re.findall(r'\b[a-z]+\b', text)
        return words
    
    def train(self, text, is_spam):
        """Train the classifier with a text sample"""
        words = self.preprocess(text)
        
        if is_spam:
            self.spam_count += 1
            for word in words:
                self.spam_words[word] += 1
                self.vocabulary.add(word)
        else:
            self.ham_count += 1
            for word in words:
                self.ham_words[word] += 1
                self.vocabulary.add(word)
    
    def calculate_probability(self, text):
        """Calculate probability of text being spam or ham"""
        words = self.preprocess(text)
        
        total_emails = self.spam_count + self.ham_count
        if total_emails == 0:
            return 0.5, 0.5
        
        # Prior probabilities
        p_spam = self.spam_count / total_emails
        p_ham = self.ham_count / total_emails
        
        # Log probabilities to avoid underflow
        log_p_spam = math.log(p_spam)
        log_p_ham = math.log(p_ham)
        
        vocab_size = len(self.vocabulary)
        total_spam_words = sum(self.spam_words.values())
        total_ham_words = sum(self.ham_words.values())
        
        # Calculate likelihoods with Laplace smoothing
        for word in words:
            # P(word|spam)
            spam_word_count = self.spam_words.get(word, 0)
            p_word_spam = (spam_word_count + 1) / (total_spam_words + vocab_size)
            log_p_spam += math.log(p_word_spam)
            
            # P(word|ham)
            ham_word_count = self.ham_words.get(word, 0)
            p_word_ham = (ham_word_count + 1) / (total_ham_words + vocab_size)
            log_p_ham += math.log(p_word_ham)
        
        # Convert back from log space for display
        # Normalize probabilities
        max_log = max(log_p_spam, log_p_ham)
        p_spam_normalized = math.exp(log_p_spam - max_log)
        p_ham_normalized = math.exp(log_p_ham - max_log)
        
        total = p_spam_normalized + p_ham_normalized
        return p_spam_normalized / total, p_ham_normalized / total
    
    def predict(self, text):
        """Predict if text is spam or ham"""
        p_spam, p_ham = self.calculate_probability(text)
        return "SPAM" if p_spam > p_ham else "HAM", p_spam, p_ham
    
    def save_model(self, filename="spam_model.json"):
        """Save the trained model"""
        model_data = {
            'spam_words': dict(self.spam_words),
            'ham_words': dict(self.ham_words),
            'spam_count': self.spam_count,
            'ham_count': self.ham_count,
            'vocabulary': list(self.vocabulary)
        }
        with open(filename, 'w') as f:
            json.dump(model_data, f)
    
    def load_model(self, filename="spam_model.json"):
        """Load a trained model"""
        if os.path.exists(filename):
            with open(filename, 'r') as f:
                model_data = json.load(f)
            self.spam_words = defaultdict(int, model_data['spam_words'])
            self.ham_words = defaultdict(int, model_data['ham_words'])
            self.spam_count = model_data['spam_count']
            self.ham_count = model_data['ham_count']
            self.vocabulary = set(model_data['vocabulary'])
            return True
        return False


class SpamDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Spam Mail Detector - Naive Bayes Classifier")
        self.root.geometry("900x700")
        self.root.configure(bg="#f0f0f0")
        
        self.classifier = NaiveBayesClassifier()
        self.load_pretrained_data()
        
        self.create_widgets()
    
    def load_pretrained_data(self):
        """Load pre-trained data or initialize with sample data"""
        if not self.classifier.load_model():
            # Sample spam training data
            spam_samples = [
                "Congratulations! You've won a free iPhone. Click here to claim now!",
                "Make money fast! Work from home and earn $5000 per week!",
                "URGENT: Your account will be closed. Verify your password immediately!",
                "Get cheap medications online. No prescription needed!",
                "You have inherited $10 million. Send your bank details to claim.",
                "Limited time offer! Buy now and get 90% discount!",
                "Free credit check! Click this link now!",
                "Lose weight fast with this miracle pill!",
                "Casino online! Win big jackpots today!",
                "Your loan has been approved. Call now!"
            ]
            
            # Sample ham (non-spam) training data
            ham_samples = [
                "Hi, can we schedule a meeting for tomorrow at 3pm?",
                "Thanks for your email. I'll review the document and get back to you.",
                "The project report is attached. Please let me know if you have questions.",
                "Reminder: Team lunch on Friday at noon.",
                "Could you please send me the updated budget spreadsheet?",
                "Great presentation today! Looking forward to the next steps.",
                "Your package has been delivered. Thanks for shopping with us.",
                "Meeting minutes from today's discussion are attached.",
                "Welcome to our newsletter. Here's this month's update.",
                "Your subscription renewal is coming up next month."
            ]
            
            # Train the classifier
            for text in spam_samples:
                self.classifier.train(text, is_spam=True)
            
            for text in ham_samples:
                self.classifier.train(text, is_spam=False)
            
            self.classifier.save_model()
    
    def create_widgets(self):
        # Title
        title_frame = tk.Frame(self.root, bg="#2c3e50", height=80)
        title_frame.pack(fill=tk.X, padx=0, pady=0)
        
        title_label = tk.Label(
            title_frame,
            text="📧 Spam Mail Detector",
            font=("Arial", 24, "bold"),
            bg="#2c3e50",
            fg="white"
        )
        title_label.pack(pady=20)
        
        # Main container
        main_frame = tk.Frame(self.root, bg="#f0f0f0")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Notebook for tabs
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Detection Tab
        detect_frame = tk.Frame(self.notebook, bg="#f0f0f0")
        self.notebook.add(detect_frame, text="  Detect Spam  ")
        
        # Training Tab
        train_frame = tk.Frame(self.notebook, bg="#f0f0f0")
        self.notebook.add(train_frame, text="  Train Model  ")
        
        # Stats Tab
        stats_frame = tk.Frame(self.notebook, bg="#f0f0f0")
        self.notebook.add(stats_frame, text="  Statistics  ")
        
        self.create_detection_tab(detect_frame)
        self.create_training_tab(train_frame)
        self.create_stats_tab(stats_frame)
    
    def create_detection_tab(self, parent):
        # Input section
        input_label = tk.Label(
            parent,
            text="Enter Email Text:",
            font=("Arial", 12, "bold"),
            bg="#f0f0f0"
        )
        input_label.pack(anchor=tk.W, pady=(10, 5))
        
        self.email_input = scrolledtext.ScrolledText(
            parent,
            height=10,
            width=80,
            font=("Arial", 10),
            wrap=tk.WORD,
            borderwidth=2,
            relief="solid"
        )
        self.email_input.pack(pady=5, padx=10, fill=tk.BOTH, expand=True)
        
        # Detect button
        detect_btn = tk.Button(
            parent,
            text="🔍 Detect Spam",
            font=("Arial", 12, "bold"),
            bg="#3498db",
            fg="white",
            activebackground="#2980b9",
            activeforeground="white",
            command=self.detect_spam,
            cursor="hand2",
            height=2,
            width=20
        )
        detect_btn.pack(pady=15)
        
        # Result section
        result_frame = tk.Frame(parent, bg="#f0f0f0")
        result_frame.pack(fill=tk.BOTH, expand=True, pady=10, padx=10)
        
        self.result_label = tk.Label(
            result_frame,
            text="",
            font=("Arial", 16, "bold"),
            bg="#f0f0f0",
            fg="#2c3e50",
            height=2
        )
        self.result_label.pack()
        
        self.probability_label = tk.Label(
            result_frame,
            text="",
            font=("Arial", 11),
            bg="#f0f0f0",
            fg="#7f8c8d"
        )
        self.probability_label.pack()
    
    def create_training_tab(self, parent):
        # Instructions
        instr_label = tk.Label(
            parent,
            text="Train the model with new email samples:",
            font=("Arial", 12, "bold"),
            bg="#f0f0f0"
        )
        instr_label.pack(anchor=tk.W, pady=(10, 5), padx=10)
        
        # Text input
        self.train_input = scrolledtext.ScrolledText(
            parent,
            height=12,
            width=80,
            font=("Arial", 10),
            wrap=tk.WORD,
            borderwidth=2,
            relief="solid"
        )
        self.train_input.pack(pady=5, padx=10, fill=tk.BOTH, expand=True)
        
        # Label selection
        label_frame = tk.Frame(parent, bg="#f0f0f0")
        label_frame.pack(pady=10)
        
        tk.Label(
            label_frame,
            text="This email is:",
            font=("Arial", 11),
            bg="#f0f0f0"
        ).pack(side=tk.LEFT, padx=5)
        
        self.email_type = tk.StringVar(value="spam")
        
        spam_radio = tk.Radiobutton(
            label_frame,
            text="Spam",
            variable=self.email_type,
            value="spam",
            font=("Arial", 10),
            bg="#f0f0f0"
        )
        spam_radio.pack(side=tk.LEFT, padx=10)
        
        ham_radio = tk.Radiobutton(
            label_frame,
            text="Not Spam (Ham)",
            variable=self.email_type,
            value="ham",
            font=("Arial", 10),
            bg="#f0f0f0"
        )
        ham_radio.pack(side=tk.LEFT, padx=10)
        
        # Train button
        train_btn = tk.Button(
            parent,
            text="📚 Train Model",
            font=("Arial", 12, "bold"),
            bg="#27ae60",
            fg="white",
            activebackground="#229954",
            activeforeground="white",
            command=self.train_model,
            cursor="hand2",
            height=2,
            width=20
        )
        train_btn.pack(pady=15)
        
        # Training status
        self.train_status = tk.Label(
            parent,
            text="",
            font=("Arial", 10),
            bg="#f0f0f0",
            fg="#27ae60"
        )
        self.train_status.pack()
    
    def create_stats_tab(self, parent):
        stats_container = tk.Frame(parent, bg="#f0f0f0")
        stats_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        title = tk.Label(
            stats_container,
            text="Model Statistics",
            font=("Arial", 16, "bold"),
            bg="#f0f0f0"
        )
        title.pack(pady=10)
        
        self.stats_text = scrolledtext.ScrolledText(
            stats_container,
            height=20,
            width=80,
            font=("Courier", 10),
            wrap=tk.WORD,
            borderwidth=2,
            relief="solid",
            bg="#ffffff"
        )
        self.stats_text.pack(pady=10, fill=tk.BOTH, expand=True)
        
        refresh_btn = tk.Button(
            stats_container,
            text="🔄 Refresh Statistics",
            font=("Arial", 11, "bold"),
            bg="#9b59b6",
            fg="white",
            activebackground="#8e44ad",
            activeforeground="white",
            command=self.update_stats,
            cursor="hand2",
            height=2
        )
        refresh_btn.pack(pady=10)
        
        self.update_stats()
    
    def detect_spam(self):
        text = self.email_input.get("1.0", tk.END).strip()
        
        if not text:
            messagebox.showwarning("Input Required", "Please enter an email text to analyze.")
            return
        
        prediction, p_spam, p_ham = self.classifier.predict(text)
        
        if prediction == "SPAM":
            self.result_label.config(
                text="⚠️ SPAM DETECTED!",
                fg="#e74c3c"
            )
        else:
            self.result_label.config(
                text="✅ NOT SPAM (HAM)",
                fg="#27ae60"
            )
        
        self.probability_label.config(
            text=f"Spam Probability: {p_spam*100:.2f}% | Ham Probability: {p_ham*100:.2f}%"
        )
    
    def train_model(self):
        text = self.train_input.get("1.0", tk.END).strip()
        
        if not text:
            messagebox.showwarning("Input Required", "Please enter an email text to train the model.")
            return
        
        is_spam = self.email_type.get() == "spam"
        self.classifier.train(text, is_spam)
        self.classifier.save_model()
        
        email_type_str = "SPAM" if is_spam else "HAM"
        self.train_status.config(
            text=f"✓ Model trained successfully with {email_type_str} sample!",
            fg="#27ae60"
        )
        self.train_input.delete("1.0", tk.END)
        
        # Update stats
        self.update_stats()
        
        # Clear status after 3 seconds
        self.root.after(3000, lambda: self.train_status.config(text=""))
    
    def update_stats(self):
        self.stats_text.delete("1.0", tk.END)
        
        total_emails = self.classifier.spam_count + self.classifier.ham_count
        vocab_size = len(self.classifier.vocabulary)
        
        stats = f"""
╔══════════════════════════════════════════════════════════╗
║             NAIVE BAYES CLASSIFIER STATISTICS            ║
╚══════════════════════════════════════════════════════════╝

📊 Training Data Summary:
   ├─ Total Training Samples: {total_emails}
   ├─ Spam Samples: {self.classifier.spam_count}
   ├─ Ham Samples: {self.classifier.ham_count}
   └─ Vocabulary Size: {vocab_size} unique words

📈 Model Information:
   ├─ Algorithm: Naive Bayes Classifier
   ├─ Smoothing: Laplace (Add-1) Smoothing
   └─ Feature Extraction: Bag of Words

🔝 Top 10 Spam Words:
"""
        # Get top spam words
        top_spam = sorted(self.classifier.spam_words.items(), 
                         key=lambda x: x[1], reverse=True)[:10]
        for i, (word, count) in enumerate(top_spam, 1):
            stats += f"   {i:2}. {word:<15} (Count: {count})\n"
        
        stats += "\n🔝 Top 10 Ham Words:\n"
        # Get top ham words
        top_ham = sorted(self.classifier.ham_words.items(), 
                        key=lambda x: x[1], reverse=True)[:10]
        for i, (word, count) in enumerate(top_ham, 1):
            stats += f"   {i:2}. {word:<15} (Count: {count})\n"
        
        self.stats_text.insert("1.0", stats)


def main():
    root = tk.Tk()
    app = SpamDetectorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
