# Momentum Scanner NSE (GitHub ऐप)

## सेटअप (एक बार)
1. GitHub पर नया repo बनाएँ (जैसे `momentum-scanner`)।
2. इस ज़िप की सारी फ़ाइलें और फ़ोल्डर (`.github` समेत) उसमें अपलोड करें।
3. Settings → Pages → Source: "Deploy from a branch", Branch: `main`, Folder: `/docs` → Save।
4. Actions टैब → "Daily Momentum Scan" → Run workflow (पहली बार हाथ से)।
5. 2-3 मिनट बाद लिंक खोलें: `https://<आपका-नाम>.github.io/momentum-scanner/`
6. मोबाइल पर लिंक खोलकर "Add to Home Screen" करें।

इसके बाद सोम-शुक्र शाम 4:30 बजे (IST) डेटा अपने आप अपडेट होगा।

## स्टॉक बदलने हों
`stocks.csv` में बदलाव करें (हर लाइन में एक स्टॉक, बिना .NS)।
