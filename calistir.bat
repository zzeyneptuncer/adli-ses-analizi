@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Adli Ses ve Goruntu Analiz Paneli baslatiliyor...
echo Tarayiciniz otomatik olarak http://localhost:8501 adresinde acilacaktir.
echo Kapatmak icin bu pencereyi kapatabilir veya Ctrl+C basabilirsiniz.
echo.
".\.venv\Scripts\python.exe" -m streamlit run app.py
pause
