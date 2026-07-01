//background.js - 背景服務腳本
class FakeNewsService {
    constructor() {
        this.apiUrl = 'http://127.0.0.1:5000/api';
        this.setupContextMenu();
        this.setupMessageHandling();
    }
    
    setupContextMenu() {
        // 建立右鍵選單
        chrome.runtime.onInstalled.addListener(() => {
            chrome.contextMenus.create({
                id: 'analyze-text',
                title: '檢測假訊息',
                contexts: ['selection']
            });
        });
        
        // 處理右鍵選單點擊
        chrome.contextMenus.onClicked.addListener((info, tab) => {
            if (info.menuItemId === 'analyze-text' && info.selectionText) {
                this.analyzeText(info.selectionText, tab.id);
            }
        });
    }
    
    setupMessageHandling() {
        // 處理來自content script的訊息
        chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
            if (request.action === 'analyzeText') {
                this.analyzeText(request.text, sender.tab.id)
                    .then(result => sendResponse(result))
                    .catch(error => sendResponse({
                        success: false,
                        error: error.message
                    }));
                return true; // 表示會異步回應
            }
        });
    }
    
    async analyzeText(text, tabId) {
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
            
            // 發送結果到content script
            chrome.tabs.sendMessage(tabId, {
                action: 'showResult',
                result: result
            });
            
            return result;
            
        } catch (error) {
            console.error('分析失敗:', error);
            
            // 發送錯誤訊息到content script
            chrome.tabs.sendMessage(tabId, {
                action: 'showError',
                error: error.message
            });
            
            throw error;
        }

    }
}