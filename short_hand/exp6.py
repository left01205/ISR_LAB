# pip install SpeechRecognition pyaudio
import speech_recognition as sr
COMMANDS = {"forward": "Moving forward", "back": "Moving backward",
            "left": "Turning left", "right": "Turning right",
            "stop": "Stopping"}
def execute(text):
    words = text.lower().split()
    if "stop" in words:                  # safety: stop has priority
        return COMMANDS["stop"]
    for word in words:
        if word in COMMANDS:
            return COMMANDS[word]
    return "Unknown command"
def main():
    rec = sr.Recognizer()
    with sr.Microphone() as mic:
        rec.adjust_for_ambient_noise(mic, duration=1)
        print("Speak a command ('exit' to quit)")
        while True:
            audio = rec.listen(mic, phrase_time_limit=4)
            try:
                text = rec.recognize_google(audio)   # needs internet
            except sr.UnknownValueError:
                print("Could not understand")
                continue
            except sr.RequestError as err:
                print("Service error:", err)
                break
            print("Heard:", text)
            if "exit" in text.lower().split():
                break
            print("Robot:", execute(text))

if__name__=="__main__":
  main()
if __name__ == "__main__":
    main()
