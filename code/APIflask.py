from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import re
import os
import time
import logging
import pickle
from functools import wraps

# 設置日誌
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class FakeNewsAPI:
    """假訊息檢測API類別"""
    def __init__(self, model_path='best_model', max_length=512):
        self.model_path = model_path
        self.max_length = max_length
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.tokenizer = None
        self.load_model()
        
        # 建立Flask應用
        self.app = Flask(__name__)
        CORS(self.app)  # 允許跨域請求
        
        # 設置路由
        self.setup_routes()
        
        logger.info(f"API服務已初始化，使用設備: {self.device}")
    
    def load_model(self):
        """載入預訓練模型"""
        try:
            # 載入配置
            config_path = os.path.join(self.model_path, 'config.pkl')
            if os.path.exists(config_path):
                with open(config_path, 'rb') as f:
                    config = pickle.load(f)
                self.max_length = config.get('max_length', 512)
            
            # 載入tokenizer和模型
            self.tokenizer = BertTokenizer.from_pretrained(self.model_path)
            self.model = BertForSequenceClassification.from_pretrained(self.model_path)
            self.model.to(self.device)
            self.model.eval()
            
            logger.info("模型載入成功")
            
        except Exception as e:
            logger.error(f"模型載入失敗: {e}")
            raise e
    
    def preprocess_text(self, text):
        """文字預處理"""
        if not text or not isinstance(text, str):
            return ""
        
        # 移除多餘空格和換行
        text = re.sub(r'\s+', ' ', text)
        # 移除特殊符號和超連結
        text = re.sub(r'http[s]?://\S+', '', text)
        text = re.sub(r'[^\w\s\u4e00-\u9fff.,!?;:]', '', text)
        
        # 限制長度
        if len(text) > 5000:
            text = text[:5000]
            
        return text.strip()
    
    def predict(self, text):
        """預測文本真假"""
        start_time = time.time()
        
        try:
            # 預處理文本
            processed_text = self.preprocess_text(text)
            
            if not processed_text:
                return {
                    'success': False,
                    'error': '文本內容為空或無效',
                    'processing_time': time.time() - start_time
                }
            
            # Tokenize
            encoding = self.tokenizer(
                processed_text,
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            # 預測
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                probabilities = torch.softmax(outputs.logits, dim=-1)
                prediction = torch.argmax(outputs.logits, dim=-1)
            
            processing_time = time.time() - start_time
            
            result = {
                'success': True,
                'prediction': int(prediction[0]),  # 0: 真訊息, 1: 假訊息
                'label': '假訊息' if prediction[0] == 1 else '真訊息',
                'confidence': float(probabilities[0][prediction[0]]),
                'probabilities': {
                    'real': float(probabilities[0][0]),
                    'fake': float(probabilities[0][1])
                },
                'processing_time': processing_time,
                'text_length': len(processed_text)
            }
            
            logger.info(f"預測完成: {result['label']}, 信心度: {result['confidence']:.4f}, 處理時間: {processing_time:.4f}s")
            
            return result
            
        except Exception as e:
            logger.error(f"預測過程發生錯誤: {e}")
            return {
                'success': False,
                'error': str(e),
                'processing_time': time.time() - start_time
            }
    
    def rate_limit(self, max_requests=100, window=3600):
        """簡單的速率限制裝飾器"""
        def decorator(f):
            @wraps(f)
            def wrapper(*args, **kwargs):
                # 這裡可以實現更複雜的速率限制邏輯
                return f(*args, **kwargs)
            return wrapper
        return decorator
    
    def setup_routes(self):
        """設置API路由"""
        
        @self.app.route('/')
        def home():
            return jsonify({
                'message': '假訊息檢測API服務',
                'version': '1.0.0',
                'status': 'running',
                'endpoints': {
                    'predict': '/api/predict (POST)',
                    'health': '/api/health (GET)',
                    'batch_predict': '/api/batch_predict (POST)'
                }
            })
        
        @self.app.route('/api/health')
        def health_check():
            """健康檢查端點"""
            return jsonify({
                'status': 'healthy',
                'model_loaded': self.model is not None,
                'device': str(self.device),
                'timestamp': time.time()
            })
        
        @self.app.route('/api/predict', methods=['POST'])
        @self.rate_limit(max_requests=100)
        def predict_endpoint():
            """單一文本預測端點"""
            try:
                data = request.get_json()
                
                if not data:
                    return jsonify({
                        'success': False,
                        'error': '請提供JSON數據'
                    }), 400
                
                text = data.get('text', '')
                
                if not text:
                    return jsonify({
                        'success': False,
                        'error': '請提供文本內容'
                    }), 400
                
                result = self.predict(text)
                
                if result['success']:
                    return jsonify(result)
                else:
                    return jsonify(result), 500
                    
            except Exception as e:
                logger.error(f"API端點錯誤: {e}")
                return jsonify({
                    'success': False,
                    'error': '服務器內部錯誤'
                }), 500
        
        @self.app.route('/api/batch_predict', methods=['POST'])
        @self.rate_limit(max_requests=10)
        def batch_predict_endpoint():
            """批量預測端點"""
            try:
                data = request.get_json()
                texts = data.get('texts', [])
                
                if not texts or not isinstance(texts, list):
                    return jsonify({
                        'success': False,
                        'error': '請提供文本列表'
                    }), 400
                
                if len(texts) > 50:  # 限制批量大小
                    return jsonify({
                        'success': False,
                        'error': '批量大小不能超過50'
                    }), 400
                
                results = []
                start_time = time.time()
                
                for i, text in enumerate(texts):
                    result = self.predict(text)
                    result['index'] = i
                    results.append(result)
                
                total_time = time.time() - start_time
                
                return jsonify({
                    'success': True,
                    'results': results,
                    'total_count': len(texts),
                    'total_processing_time': total_time
                })
                
            except Exception as e:
                logger.error(f"批量預測錯誤: {e}")
                return jsonify({
                    'success': False,
                    'error': '服務器內部錯誤'
                }), 500
        
        @self.app.errorhandler(404)
        def not_found(error):
            return jsonify({
                'success': False,
                'error': '端點不存在'
            }), 404
        
        @self.app.errorhandler(500)
        def internal_error(error):
            return jsonify({
                'success': False,
                'error': '服務器內部錯誤'
            }), 500
    
    def run(self, host='127.0.0.1', port=5000, debug=False):
        """啟動API服務"""
        logger.info(f"啟動API服務於 http://{host}:{port}")
        self.app.run(host=host, port=port, debug=debug, threaded=True)


# 主要執行程式
if __name__ == "__main__":
    # 檢查模型是否存在
    model_path = '/Users/youkaixi/Documents/school/專題/best_model'
    if not os.path.exists(model_path):
        print(f"錯誤: 找不到模型檔案於 {model_path}")
        print("請先執行模型訓練程式生成模型檔案")
        exit(1)
    
    try:
        # 建立API服務
        api = FakeNewsAPI(model_path=model_path)
        
        # 啟動服務
        api.run(host='127.0.0.1', port=5000, debug=False)
        
    except Exception as e:
        logger.error(f"啟動服務失敗: {e}")
        exit(1)


# 測試API的Python腳本
def test_api():
    """測試API功能的函數"""
    import requests
    import json
    
    api_url = "http://127.0.0.1:5000"
    
    # 測試健康檢查
    response = requests.get(f"{api_url}/api/health")
    print("健康檢查:", response.json())
    
    # 測試單一預測
    test_data = {
        "text": "震驚！多喝檸檬水竟能治百病，醫生都不敢說的秘密！"
    }
    
    response = requests.post(
        f"{api_url}/api/predict",
        json=test_data,
        headers={'Content-Type': 'application/json'}
    )
    
    print("預測結果:", json.dumps(response.json(), ensure_ascii=False, indent=2))
    
    # 測試批量預測
    batch_data = {
        "texts": [
            "震驚！多喝檸檬水竟能治百病",
            "疾管署今日發布最新防疫措施公告",
            "按此連結領取免費iPhone15，活動只到今天"
        ]
    }
    
    response = requests.post(
        f"{api_url}/api/batch_predict",
        json=batch_data,
        headers={'Content-Type': 'application/json'}
    )
    
    print("批量預測結果:", json.dumps(response.json(), ensure_ascii=False, indent=2))

# 如果要測試API，取消註釋下面這行
# test_api()