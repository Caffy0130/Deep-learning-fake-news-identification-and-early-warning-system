document.addEventListener('DOMContentLoaded', async function() {
    const statusDot = document.getElementById('statusDot');
    const statusText = document.getElementById('statusText');
    const statusDetails = document.getElementById('statusDetails');
    const analyzeBtn = document.getElementById('analyzeBtn');
    
    // 檢查API狀態
    async function checkAPIStatus() {
        try {
            const response = await fetch('http://127.0.0.1:5000/api/health');
            const data = await response.json();
            
            if (data.status === 'healthy') {
                statusDot.className = 'status-dot status-online';
                statusText.textContent = 'API服務正常';
                statusDetails.textContent = `設備: ${data.device.toUpperCase()} | 模型已載入: ${data.model_loaded ? '是' : '否'}`;
                analyzeBtn.disabled = false;
            } else {
                throw new Error('API狀態異常');
            }
        } catch (error) {
            statusDot.className = 'status-dot status-offline';
            statusText.textContent = 'API服務離線';
            statusDetails.textContent = '請確保Flask服務正在運行';
            analyzeBtn.disabled = true;
        }
    }
    
    // 重新分析按鈕事件
    analyzeBtn.addEventListener('click', async function() {
        analyzeBtn.textContent = '分析中...';
        analyzeBtn.disabled = true;
        
        try {
            const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
            
            chrome.tabs.sendMessage(tab.id, { action: 'reanalyze' }, (response) => {
                if (chrome.runtime.lastError) {
                    console.warn('[popup] sendMessage lastError:', chrome.runtime.lastError.message);
                    statusDetails.textContent = `重新分析失敗：${chrome.runtime.lastError.message}`;
                }
                 else {
                    console.log('[popup] reanalyze response:', response);
                    statusDetails.textContent = response?.ok ? '已重新分析' : '已送出指令（但未收到 ok）';
                }

  analyzeBtn.textContent = '重新分析當前頁面';
  analyzeBtn.disabled = false;
});

            
        } catch (error) {
            console.error('重新分析失敗:', error);
            analyzeBtn.textContent = '重新分析當前頁面';
            analyzeBtn.disabled = false;
        }
    });
    
    // 初始化狀態檢查
    await checkAPIStatus();
    
    // 每5秒檢查一次API狀態
    setInterval(checkAPIStatus, 5000);
});