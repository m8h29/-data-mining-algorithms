import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

class DataMiningApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Data Mining - Network Intrusion Detection")
        self.root.geometry("500x350")

        tk.Label(root, text="Network Security Data Mining", font=("Arial", 16, "bold")).pack(pady=10)

        tk.Button(root, text="Load Dataset", width=25, command=self.load_data).pack(pady=10)
        tk.Button(root, text="Train Model", width=25, command=self.train_model).pack(pady=10)
        tk.Button(root, text="Show Graph", width=25, command=self.show_graph).pack(pady=10)

        self.status = tk.Label(root, text="Status: Waiting", fg="blue")
        self.status.pack(pady=20)

        self.df = None
        self.model = None
        self.y_test = None
        self.y_pred = None

    def load_data(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if file_path:
            self.df = pd.read_csv(file_path)
            self.status.config(text="Dataset Loaded Successfully ✔", fg="green")
        else:
            messagebox.showerror("Error", "No file selected")

    def train_model(self):
        if self.df is None:
            messagebox.showerror("Error", "Please load dataset first")
            return

        X = self.df.iloc[:, :-1]
        y = self.df.iloc[:, -1]

        X = pd.get_dummies(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42
        )

        self.model = RandomForestClassifier(n_estimators=100)
        self.model.fit(X_train, y_train)

        self.y_test = y_test
        self.y_pred = self.model.predict(X_test)

        acc = accuracy_score(y_test, self.y_pred)
        self.status.config(text=f"Model Trained | Accuracy: {acc:.4f}", fg="green")

    def show_graph(self):
        if self.y_test is None:
            messagebox.showerror("Error", "Train model first")
            return

        cm = confusion_matrix(self.y_test, self.y_pred)

        plt.figure()
        plt.imshow(cm)
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.colorbar()
        plt.show()


if __name__ == "__main__":
    root = tk.Tk()
    app = DataMiningApp(root)
    root.mainloop()
