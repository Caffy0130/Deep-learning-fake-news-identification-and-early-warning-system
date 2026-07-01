import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import re
import os
from tqdm import tqdm
import pickle

class FakeNewsDataset(Dataset):
    """假訊息數據集類別"""
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }

class FakeNewsDetector:
    """假訊息辨識器主類別"""
    def __init__(self, model_name='bert-base-chinese', max_length=512, confidence_threshold=0.5):
        self.model_name = model_name
        self.max_length = max_length
        self.confidence_threshold = confidence_threshold  # 新增：信心度閾值
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def preprocess_text(self, text):
        """文字預處理"""
        # 移除多餘空格和換行
        text = re.sub(r'\s+', ' ', text)
        # 移除特殊符號和超連結
        text = re.sub(r'http[s]?://\S+', '', text)
        text = re.sub(r'[^\w\s\u4e00-\u9fff]', '', text)
        return text.strip()
    
    def load_and_preprocess_data(self, data_paths):
        """載入並預處理資料集"""
        all_data = []
        
        for path in data_paths:
            try:
                if path.endswith('.csv'):
                    df = pd.read_csv(path, encoding='utf-8')
                elif path.endswith('.xlsx'):
                    df = pd.read_excel(path)
                
                # 標準化欄位名稱
                if 'text' in df.columns and 'label' in df.columns:
                    df = df[['text', 'label']]
                elif 'content' in df.columns and 'label' in df.columns:
                    df = df.rename(columns={'content': 'text'})
                
                all_data.append(df)
                print(f"成功載入 {path}: {len(df)} 筆資料")
                
            except Exception as e:
                print(f"載入 {path} 時發生錯誤: {e}")
        
        # 合併所有資料
        combined_data = pd.concat(all_data, ignore_index=True)
        
        # 預處理文字
        combined_data['text'] = combined_data['text'].apply(self.preprocess_text)
        
        # 移除空白資料
        combined_data = combined_data.dropna().reset_index(drop=True)
        
        # 確保標籤為 0(真) 和 1(假)
        combined_data['label'] = combined_data['label'].astype(int)
        
        print(f"總共載入 {len(combined_data)} 筆有效資料")
        print(f"真訊息: {sum(combined_data['label'] == 0)} 筆")
        print(f"假訊息: {sum(combined_data['label'] == 1)} 筆")
        
        return combined_data
    
    def create_data_loaders(self, texts, labels, batch_size=16):
        """建立資料載入器"""
        X_train, X_val, y_train, y_val = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        train_dataset = FakeNewsDataset(X_train, y_train, self.tokenizer, self.max_length)
        val_dataset = FakeNewsDataset(X_val, y_val, self.tokenizer, self.max_length)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)
        
        return train_loader, val_loader
    
    def initialize_model(self):
        """初始化BERT模型"""
        self.model = BertForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2
        )
        self.model.to(self.device)
    
    def train(self, train_loader, val_loader, epochs=3, learning_rate=2e-5):
        """訓練模型"""
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        
        best_val_f1 = 0
        training_history = []
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            
            # 訓練階段
            self.model.train()
            train_loss = 0
            train_predictions = []
            train_labels = []
            
            for batch in tqdm(train_loader, desc="Training"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                optimizer.zero_grad()
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                
                predictions = torch.argmax(outputs.logits, dim=-1)
                train_predictions.extend(predictions.cpu().numpy())
                train_labels.extend(labels.cpu().numpy())
            
            # 計算訓練指標
            train_acc = accuracy_score(train_labels, train_predictions)
            train_f1 = f1_score(train_labels, train_predictions)
            
            # 驗證階段
            val_acc, val_f1, val_precision, val_recall = self.evaluate(val_loader)
            
            print(f"Train Loss: {train_loss/len(train_loader):.4f}")
            print(f"Train Acc: {train_acc:.4f}, Train F1: {train_f1:.4f}")
            print(f"Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
            print(f"Val Precision: {val_precision:.4f}, Val Recall: {val_recall:.4f}")
            
            # 儲存最佳模型
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                self.save_model('best_model')
                print("儲存最佳模型")
            
            training_history.append({
                'epoch': epoch + 1,
                'train_acc': train_acc,
                'train_f1': train_f1,
                'val_acc': val_acc,
                'val_f1': val_f1,
                'val_precision': val_precision,
                'val_recall': val_recall
            })
        
        return training_history
    
    def evaluate(self, data_loader):
        """評估模型"""
        self.model.eval()
        predictions = []
        true_labels = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Evaluating"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                batch_predictions = torch.argmax(outputs.logits, dim=-1)
                predictions.extend(batch_predictions.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())
        
        accuracy = accuracy_score(true_labels, predictions)
        f1 = f1_score(true_labels, predictions)
        precision = precision_score(true_labels, predictions)
        recall = recall_score(true_labels, predictions)
        
        return accuracy, f1, precision, recall
    
    def predict_single(self, text):
        """
        單一文本預測（含模稜兩可判定）
        
        Returns:
            dict: 包含預測結果的字典
                - prediction: 0(真訊息), 1(假訊息), 2(模稜兩可)
                - category: 分類名稱
                - confidence: 信心度
                - probabilities: 各類別機率
        """
        self.model.eval()
        processed_text = self.preprocess_text(text)
        
        encoding = self.tokenizer(
            processed_text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probabilities = torch.softmax(outputs.logits, dim=-1)
            prediction = torch.argmax(outputs.logits, dim=-1)
            max_confidence = float(probabilities[0][prediction[0]])
        
        # 判斷是否為模稜兩可
        if max_confidence < self.confidence_threshold:
            final_prediction = 2  # 模稜兩可
            category = '模稜兩可'
        else:
            final_prediction = int(prediction[0])
            category = '真訊息' if final_prediction == 0 else '假訊息'
        
        return {
            'prediction': final_prediction,  # 0: 真訊息, 1: 假訊息, 2: 模稜兩可
            'category': category,
            'confidence': max_confidence,
            'probabilities': {
                'real': float(probabilities[0][0]),
                'fake': float(probabilities[0][1])
            },
            'is_ambiguous': max_confidence < self.confidence_threshold
        }
    
    def predict_batch(self, texts):
        """
        批量文本預測（含模稜兩可判定）
        
        Args:
            texts: 文本列表
            
        Returns:
            list: 預測結果列表
        """
        results = []
        for text in tqdm(texts, desc="批量預測"):
            result = self.predict_single(text)
            results.append(result)
        return results
    
    def evaluate_with_ambiguous(self, data_loader):
        """
        評估模型（考慮模稜兩可類別）
        
        Returns:
            dict: 包含各種統計資訊
        """
        self.model.eval()
        predictions = []
        true_labels = []
        ambiguous_count = 0
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="評估中"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                probabilities = torch.softmax(outputs.logits, dim=-1)
                batch_predictions = torch.argmax(outputs.logits, dim=-1)
                max_probs = torch.max(probabilities, dim=-1)[0]
                
                # 判斷模稜兩可
                for i, (pred, prob) in enumerate(zip(batch_predictions, max_probs)):
                    if prob < self.confidence_threshold:
                        predictions.append(2)  # 模稜兩可
                        ambiguous_count += 1
                    else:
                        predictions.append(pred.item())
                    true_labels.append(labels[i].item())
        
        # 計算統計資訊
        total = len(predictions)
        real_count = sum(1 for p in predictions if p == 0)
        fake_count = sum(1 for p in predictions if p == 1)
        
        # 只計算非模稜兩可的準確率
        non_ambiguous_mask = [p != 2 for p in predictions]
        if sum(non_ambiguous_mask) > 0:
            filtered_predictions = [p for p, mask in zip(predictions, non_ambiguous_mask) if mask]
            filtered_labels = [l for l, mask in zip(true_labels, non_ambiguous_mask) if mask]
            accuracy = accuracy_score(filtered_labels, filtered_predictions)
            f1 = f1_score(filtered_labels, filtered_predictions)
        else:
            accuracy = 0
            f1 = 0
        
        return {
            'accuracy': accuracy,
            'f1_score': f1,
            'total_samples': total,
            'real_count': real_count,
            'fake_count': fake_count,
            'ambiguous_count': ambiguous_count,
            'ambiguous_ratio': ambiguous_count / total,
            'predictions': predictions,
            'true_labels': true_labels
        }
    
    def save_model(self, save_path):
        """儲存模型"""
        os.makedirs(save_path, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        
        # 儲存預處理參數
        config = {
            'model_name': self.model_name,
            'max_length': self.max_length,
            'confidence_threshold': self.confidence_threshold
        }
        with open(os.path.join(save_path, 'config.pkl'), 'wb') as f:
            pickle.dump(config, f)
        
        print(f"模型已儲存至 {save_path}")
    
    def load_model(self, model_path):
        """載入模型"""
        # 載入配置
        with open(os.path.join(model_path, 'config.pkl'), 'rb') as f:
            config = pickle.load(f)
        
        self.model_name = config['model_name']
        self.max_length = config['max_length']
        self.confidence_threshold = config.get('confidence_threshold', 0.5)
        
        # 載入模型和tokenizer
        self.tokenizer = BertTokenizer.from_pretrained(model_path)
        self.model = BertForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        
        print(f"模型已從 {model_path} 載入")
        print(f"信心度閾值: {self.confidence_threshold}")


# 主要執行程式
if __name__ == "__main__":
    # 初始化檢測器（設定信心度閾值為 0.5）
    detector = FakeNewsDetector(
        model_name='hfl/chinese-bert-wwm-ext',
        confidence_threshold=0.5
    )
    
    # 資料集路徑 (請根據實際情況修改)
    data_paths = [
        '/Users/youkaixi/Documents/school/專題/code/images/dataset.csv'
        # 可加入更多資料集
    ]
    
    # 載入和預處理資料
    print("載入資料集...")
    data = detector.load_and_preprocess_data(data_paths)
    
    # 建立資料載入器
    print("建立資料載入器...")
    train_loader, val_loader = detector.create_data_loaders(
        data['text'].values,
        data['label'].values,
        batch_size=16
    )
    
    # 初始化和訓練模型
    print("初始化BERT模型...")
    detector.initialize_model()
    
    print("開始訓練...")
    history = detector.train(train_loader, val_loader, epochs=3)
    
    # 測試單一預測（含模稜兩可）
    print("\n" + "="*50)
    print("測試預測功能")
    print("="*50)
    
    test_texts = [
        "震驚！多喝檸檬水竟能治百病",
        "根據衛福部最新統計，今年流感疫苗接種率達到65%",
        "這個消息可能是真的也可能是假的"
    ]
    
    for text in test_texts:
        result = detector.predict_single(text)
        print(f"\n測試文本: {text}")
        print(f"預測結果: {result['category']}")
        print(f"信心度: {result['confidence']:.4f}")
        print(f"詳細機率 - 真訊息: {result['probabilities']['real']:.4f}, "
              f"假訊息: {result['probabilities']['fake']:.4f}")
        if result['is_ambiguous']:
            print("⚠️  此文本被判定為模稜兩可")
    
    # 評估驗證集（含模稜兩可統計）
    print("\n" + "="*50)
    print("驗證集評估（含模稜兩可統計）")
    print("="*50)
    eval_results = detector.evaluate_with_ambiguous(val_loader)
    print(f"準確率（排除模稜兩可）: {eval_results['accuracy']:.4f}")
    print(f"F1 分數（排除模稜兩可）: {eval_results['f1_score']:.4f}")
    print(f"總樣本數: {eval_results['total_samples']}")
    print(f"真訊息: {eval_results['real_count']} ({eval_results['real_count']/eval_results['total_samples']*100:.1f}%)")
    print(f"假訊息: {eval_results['fake_count']} ({eval_results['fake_count']/eval_results['total_samples']*100:.1f}%)")
    print(f"模稜兩可: {eval_results['ambiguous_count']} ({eval_results['ambiguous_ratio']*100:.1f}%)")