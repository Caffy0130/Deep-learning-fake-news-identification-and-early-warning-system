class FakeNewsDetector {
    constructor() {
        this.apiUrl = 'http://127.0.0.1:5000/api';
        this.isAnalyzing = false;
        this.resultContainer = null;
        this.init();
    }
    
    init() {
        this.createResultContainer();
        this.setupMessageHandling();
        
        // 頁面載入後自動分析
        if (document.readyState === 'loading') {
            document.addEventListener('DOMContentLoaded', () => {
                setTimeout(() => this.autoAnalyze(), 2000);
            });
        } else {
            setTimeout(() => this.autoAnalyze(), 2000);
        }
    }
    
    createResultContainer() {
        this.resultContainer = document.createElement('div');
        this.resultContainer.id = 'fake-news-detector-result';
        this.resultContainer.style.cssText = `
            position: fixed;
            top: 20px;
            right: 20px;
            width: 300px;
            max-height: 200px;
            background: white;
            border-radius: 8px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);
            z-index: 999999;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            font-size: 14px;
            display: none;
            overflow: hidden;
            border: 2px solid #e0e0e0;
        `;
        
        document.body.appendChild(this.resultContainer);
    }
    
    setupMessageHandling() {
        chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
        if (request.action === 'reanalyze') {
        try {
            if (this.isAnalyzing) {
                sendResponse({ ok: false, reason: 'busy' });
            return;
            }

            const mainText = this.extractMainText();
            if (!mainText || mainText.length < 50) {
                this.showError('抓到的文字太短，無法分析（請確認頁面有文章內容）');
                sendResponse({ ok: false, reason: 'text_too_short' });
            return;
            }

            this.showLoading();
            // 不用 await，直接觸發即可（最小改動、也不需要 return true）
            this.analyzeText(mainText);

            sendResponse({ ok: true });
        } 
        catch (e) {
            sendResponse({ ok: false, error: String(e) });
        }
        return;
    }

    // 原本的功能保留
    if (request.action === 'showResult') {
      this.showResult(request.result);
      sendResponse?.({ ok: true });
      return;
    } else if (request.action === 'showError') {
      this.showError(request.error);
      sendResponse?.({ ok: true });
      return;
    }

    // 沒匹配到也回一下，避免某些情況還是噴錯
    sendResponse?.({ ok: false, reason: 'unknown_action' });
  });
}

    
    extractMainText() {
        const selectors = [
            'article',
            '[role="main"]',
            '.main-content',
            '.content',
            '.post-content',
            '.entry-content',
            '.article-content',
            'main',
            '#main',
            '#content'
        ];
        
        let mainText = '';
        
        for (const selector of selectors) {
            const element = document.querySelector(selector);
            if (element) {
                mainText = this.cleanText(element.innerText);
                break;
            }
        }
        
        if (!mainText) {
            const bodyText = document.body.innerText;
            mainText = this.cleanText(bodyText);
        }
        
        return mainText.substring(0, 100);
    }
    
    cleanText(text) {
        return text
            .replace(/\s+/g, ' ')
            .replace(/\n+/g, ' ')
            .trim();
    }
    
    async autoAnalyze() {
        if (this.isAnalyzing) return;
        
        const mainText = this.extractMainText();
        
        if (mainText.length < 50) {
            return;
        }
        
        this.showLoading();
        await this.analyzeText(mainText);
    }
    
    async analyzeText(text) {
        this.isAnalyzing = true;
        
        try {
            const response = await fetch(`${this.apiUrl}/predict`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ text: text })
            });
            
            if (!response.ok) {
                throw new Error(`API請求失敗: ${response.status}`);
            }
            
            const result = await response.json();
            this.showResult(result);
            
        } catch (error) {
            console.error('分析失敗:', error);
            this.showError(error.message);
        } finally {
            this.isAnalyzing = false;
        }
    }
    
    showLoading() {
        this.resultContainer.innerHTML = `
            <div style="padding: 16px; text-align: center;">
                <div style="display: inline-block; width: 20px; height: 20px; border: 2px solid #f3f3f3; border-radius: 50%; border-top: 2px solid #3498db; animation: spin 1s linear infinite;"></div>
                <div style="margin-top: 8px; color: #666;">正在檢測...</div>
            </div>
            <style>
                @keyframes spin {
                    0% { transform: rotate(0deg); }
                    100% { transform: rotate(360deg); }
                }
            </style>
        `;
        this.resultContainer.style.display = 'block';
    }
    
    showResult(result) {
        if (!result.success) {
            this.showError(result.error);
            return;
        }
        
        const isFake = result.prediction === 1;
        const confidence = (result.confidence * 100).toFixed(1);
        
        const backgroundColor = isFake ? '#ffe6e6' : '#e6ffe6';
        const borderColor = isFake ? '#ff4444' : '#44aa44';
        const textColor = isFake ? '#cc0000' : '#008800';
        const icon = isFake ? '⚠️' : '✅';
        
        this.resultContainer.style.backgroundColor = backgroundColor;
        this.resultContainer.style.borderColor = borderColor;
        
        this.resultContainer.innerHTML = `
            <div style="padding: 16px;">
                <div style="display: flex; align-items: center; margin-bottom: 8px;">
                    <span style="font-size: 20px; margin-right: 8px;">${icon}</span>
                    <span style="font-weight: bold; color: ${textColor}; font-size: 16px;">
                        ${result.label}
                    </span>
                </div>
                <div style="color: #666; margin-bottom: 8px;">
                    信心度: ${confidence}%
                </div>
                <div style="font-size: 12px; color: #888;">
                    處理時間: ${(result.processing_time * 1000).toFixed(0)}ms
                </div>
                <button id="close-detector-result" style="
                    position: absolute;
                    top: 8px;
                    right: 8px;
                    background: none;
                    border: none;
                    font-size: 16px;
                    cursor: pointer;
                    color: #999;
                ">×</button>
            </div>
        `;
        
        this.resultContainer.style.display = 'block';
        
        document.getElementById('close-detector-result').addEventListener('click', () => {
            this.hideResult();
        });
        
        setTimeout(() => {
            this.hideResult();
        }, 10000);
    }
    
    showError(error) {
        this.resultContainer.style.backgroundColor = '#fff3cd';
        this.resultContainer.style.borderColor = '#ffc107';
        
        this.resultContainer.innerHTML = `
            <div style="padding: 16px;">
                <div style="display: flex; align-items: center; margin-bottom: 8px;">
                    <span style="font-size: 20px; margin-right: 8px;">⚠️</span>
                    <span style="font-weight: bold; color: #856404;">檢測失敗</span>
                </div>
                <div style="color: #666; font-size: 12px;">
                    ${error}
                </div>
                <button id="close-detector-result" style="
                    position: absolute;
                    top: 8px;
                    right: 8px;
                    background: none;
                    border: none;
                    font-size: 16px;
                    cursor: pointer;
                    color: #999;
                ">×</button>
            </div>
        `;
        
        this.resultContainer.style.display = 'block';
        
        document.getElementById('close-detector-result').addEventListener('click', () => {
            this.hideResult();
        });
        
        setTimeout(() => {
            this.hideResult();
        }, 5000);
    }
    
    hideResult() {
        this.resultContainer.style.display = 'none';
    }
}

new FakeNewsDetector();
