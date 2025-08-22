import speech_recognition as sr
from transformers import BartTokenizer, BartForConditionalGeneration
from gtts import gTTS
import os

def speech_to_text(audio_file_path):
    recognizer = sr.Recognizer()
    with sr.AudioFile(audio_file_path) as source:
        audio = recognizer.record(source)
    try:
        text = recognizer.recognize_google(audio)
        print("Transcribed text:", text)
        return text
    except Exception as e:
        print("Error in speech recognition:", e)
        return None

def summarize_text(text):
    tokenizer = BartTokenizer.from_pretrained('facebook/bart-large-cnn')
    model = BartForConditionalGeneration.from_pretrained('facebook/bart-large-cnn')

    inputs = tokenizer([text], max_length=1024, return_tensors='pt', truncation=True)
    summary_ids = model.generate(
        inputs['input_ids'],
        num_beams=4,
        max_length=30,
        min_length=10,
        length_penalty=2.0,
        early_stopping=True
    )
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    print("Summary:", summary)
    return summary

def text_to_speech(text, output_audio_path="summary_output.mp3"):
    tts = gTTS(text, lang='en')
    tts.save(output_audio_path)
    print(f"Summary audio saved to: {output_audio_path}")

def main():
    input_audio_path = "C:\\Users\\srmvec\\Downloads\\TextToSpeech_online_19-08-2025T14_42_54_ Prabhat.wav"  # Put your input WAV audio path here

    # Step 1: Transcribe audio to text
    text = speech_to_text(input_audio_path)
    if not text:
        print("Could not transcribe audio.")
        return

    # Step 2: Summarize the transcribed text
    summary = summarize_text(text)

    # Step 3: Convert summary text to speech and save as audio
    text_to_speech(summary, "summary_output.mp3")

if __name__ == "__main__":
    main()
