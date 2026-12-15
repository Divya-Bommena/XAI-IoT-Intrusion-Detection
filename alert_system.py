import datetime

def send_alert(features):
    time = datetime.datetime.now()
    message = f"⚠️ ALERT! Intrusion detected at {time} | Features: {features}"
    
    # Save alert to log file
    with open("alerts.log", "a", encoding='utf-8') as f:
        f.write(message + "\n")

    print(message)