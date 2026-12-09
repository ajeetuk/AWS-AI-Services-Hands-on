# AWS AI Services: Hands-on (very simple, line by line)

Python + Boto3 + Google Colab. **Every code block = one Colab cell.** Copy a block (the step title is inside it), paste it into a cell, run it. Go top to bottom.

> **Important:** AWS calls can cost money. Use a training account and run the Cleanup step at the end.

**Memory trick**

| Service | Job | Main function |
|---|---|---|
| Rekognition | see (images) | `detect_labels`, `detect_faces`, `compare_faces` |
| Textract | read documents | `detect_document_text`, `analyze_document`, `analyze_expense` |
| Comprehend | understand text | `detect_sentiment`, `detect_entities` |
| Translate | convert language | `translate_text` |
| Polly | speak | `synthesize_speech` |
| Transcribe | listen | `start_transcription_job` |
| Lex | chat | `recognize_text` |

## Project folder

```
AWS AI Services Hands-on/
  README.md                  <- this file
  aws_ai_services.ipynb      <- same code as notebook cells
  data/
    street_photo.jpg         Rekognition labels
    group_faces.jpg          Rekognition faces
    face_match_1.png         Rekognition compare
    face_match_2.png         Rekognition compare
    invoice.pdf              Textract text + invoice fields
    scanned_form.jpg         Textract forms
    handwritting_notes.png   Textract handwriting
```

**Before you start:** an AWS account, an IAM user with access keys, and a Google account for Colab. In Colab upload the `data/` folder next to your notebook (Files panel).

## Step 1. Install boto3

```python
# Step 1. Install boto3
!pip install -q boto3
```

## Step 2. Add your AWS keys safely

In Colab click the **key icon (Secrets)** and add `aws_access_key` and `aws_secrets_key`. Turn on notebook access. Never paste keys into code or GitHub.

```python
# Step 2. Add your AWS keys safely
# Import the tools
import os
import boto3
from google.colab import userdata
```

```python
# Read the keys from Colab Secrets
os.environ["AWS_ACCESS_KEY_ID"] = userdata.get("aws_access_key")
os.environ["AWS_SECRET_ACCESS_KEY"] = userdata.get("aws_secrets_key")
```

```python
# Choose the AWS region (Sydney)
REGION = "ap-southeast-2"
os.environ["AWS_DEFAULT_REGION"] = REGION
```

```python
# Folder that holds our sample files
DATA = "data/"
```

```python
# Check who we are (proves the keys work)
sts = boto3.client("sts", region_name=REGION)
print("Connected as:", sts.get_caller_identity()["Arn"])
```

## Step 3. Amazon Rekognition (SEE: images)

Looks at images and finds objects, faces and emotions. No model to train. You pay per image.

```python
# Step 3. Amazon Rekognition (SEE: images)
# Amazon Rekognition = SEE. It looks at images and finds objects, faces and emotions.
# No model to train. You pay per image.

# Connect to Rekognition
rekognition = boto3.client("rekognition", region_name=REGION)
```

### 3.1 Find objects in a photo (labels)

```python
# Read the photo as bytes
with open(DATA + "street_photo.jpg", "rb") as image_file:
    photo_bytes = image_file.read()
```

```python
# Ask Rekognition what is in the photo
result = rekognition.detect_labels(Image={"Bytes": photo_bytes}, MaxLabels=20)
```

```python
# Print each label and its confidence
for label in result["Labels"]:
    print(label["Name"], round(label["Confidence"]), "%")
```

### 3.2 Find faces and their details

```python
# Read the group photo
with open(DATA + "group_faces.jpg", "rb") as image_file:
    photo_bytes = image_file.read()
```

```python
# Find all faces (Attributes ALL = age, smile, glasses, emotion)
result = rekognition.detect_faces(Image={"Bytes": photo_bytes}, Attributes=["ALL"])
```

```python
# How many faces?
print("Faces found:", len(result["FaceDetails"]))
```

```python
# Print the details of each face
for face in result["FaceDetails"]:
    print("Age range:", face["AgeRange"]["Low"], "-", face["AgeRange"]["High"])
    print("Smiling:", face["Smile"]["Value"])
    print("Eyeglasses:", face["Eyeglasses"]["Value"])
    if face.get("Emotions"):
        print("Top emotion:", face["Emotions"][0]["Type"])
    print("---")
```

### 3.3 Are these two photos the same person?

```python
# Read the first photo
with open(DATA + "face_match_1.png", "rb") as f:
    face1 = f.read()
```

```python
# Read the second photo
with open(DATA + "face_match_2.png", "rb") as f:
    face2 = f.read()
```

```python
# Compare the faces (only matches of 80% or more)
result = rekognition.compare_faces(
    SourceImage={"Bytes": face1},
    TargetImage={"Bytes": face2},
    SimilarityThreshold=80
)
```

```python
# Print the answer
if result["FaceMatches"]:
    print("Potential match. Similarity:", round(result["FaceMatches"][0]["Similarity"]), "%")
else:
    print("No match found at the selected threshold.")
```

Use face comparison only with consent and a legal basis. Similarity is not proof of identity.

## Step 4. Amazon Polly (SPEAK: text to speech)

Turns text into lifelike speech. Many voices and languages. Output: mp3, ogg, pcm.

Amazon Polly = SPEAK. It turns text into lifelike speech in many voices and languages.
Output formats: mp3, ogg or pcm.

```python
# Step 4. Amazon Polly (SPEAK: text to speech)
# Connect to Polly
polly = boto3.client("polly", region_name=REGION)
```

### 4.1 English speech

```python
# Turn text into speech
response = polly.synthesize_speech(
    Text="Welcome to the world of AI.",
    OutputFormat="mp3",
    VoiceId="Joanna"
)
```

```python
# Save the audio as an mp3 file
with open("speech.mp3", "wb") as audio_file:
    audio_file.write(response["AudioStream"].read())
```

```python
# Play it in the notebook
from IPython.display import Audio, display
display(Audio("speech.mp3"))
```

### 4.2 Hindi speech

```python
# Speak in Hindi (Aditi voice)
response = polly.synthesize_speech(
    Text="नमस्ते, आज हम AI के बारे में सीखेंगे।",
    OutputFormat="mp3",
    VoiceId="Aditi",
    LanguageCode="hi-IN"
)
```

```python
# Save and play it
with open("hindi.mp3", "wb") as audio_file:
    audio_file.write(response["AudioStream"].read())

display(Audio("hindi.mp3"))
```

### 4.3 List the US English voices

```python
# Get the voices
voices = polly.describe_voices(LanguageCode="en-US")["Voices"]
```

```python
# Print name, gender and engines
for voice in voices:
    print(voice["Name"], "| Gender:", voice["Gender"], "| Engines:", voice.get("SupportedEngines", []))
```

## Step 5. Amazon Comprehend (UNDERSTAND: text)

Finds meaning in text without training a model: language, sentiment, entities, key phrases, PII, syntax.

Amazon Comprehend = UNDERSTAND TEXT. It finds language, sentiment, entities, key phrases, PII and syntax.

No model to train.

```python
# Step 5. Amazon Comprehend (UNDERSTAND: text)
# Connect to Comprehend
comprehend = boto3.client("comprehend", region_name=REGION)
```

```python
# Our sample text
sample_text = "I love the new AWS course. The Sydney class on 10 December was amazing!"
```

### 5.1 Language

```python
# Detect the language
language_result = comprehend.detect_dominant_language(Text=sample_text)
```

```python
# Print it
print(language_result["Languages"])
```

### 5.2 Sentiment

```python
# Detect sentiment (POSITIVE / NEGATIVE / NEUTRAL / MIXED)
sentiment = comprehend.detect_sentiment(Text=sample_text, LanguageCode="en")
```

```python
# Print the result
print("Sentiment:", sentiment["Sentiment"])
print("Scores:", sentiment["SentimentScore"])
```

### 5.3 Entities (people, places, dates)

```python
# Detect entities
entities = comprehend.detect_entities(Text=sample_text, LanguageCode="en")
```

```python
# Print each entity
for entity in entities["Entities"]:
    print(entity["Text"], "->", entity["Type"], entity["Score"])
```

### 5.4 Key phrases

```python
# Detect key phrases
phrases = comprehend.detect_key_phrases(Text=sample_text, LanguageCode="en")
```

```python
# Print each phrase
for phrase in phrases["KeyPhrases"]:
    print("Key phrase:", phrase["Text"])
```

### 5.5 PII (personal information)

```python
# A text with personal data
pii_text = "My name is Rahul, email rahul@example.com, phone 9876543210."
```

```python
# Detect PII
pii = comprehend.detect_pii_entities(Text=pii_text, LanguageCode="en")
```

```python
# Print the type and the value
for item in pii["Entities"]:
    value = pii_text[item["BeginOffset"]:item["EndOffset"]]
    print(item["Type"], "->", value)
```

### 5.6 Syntax (parts of speech)

```python
# Detect syntax
syntax = comprehend.detect_syntax(Text="AWS makes AI easy.", LanguageCode="en")
```

```python
# Print each word and its type (NOUN, VERB ...)
for token in syntax["SyntaxTokens"]:
    print(token["Text"], "->", token["PartOfSpeech"]["Tag"])
```

### 5.7 Many reviews at once (batch)

```python
# Three reviews
reviews = [
    "Great product, fast delivery!",
    "Worst service ever. Very disappointed.",
    "It is okay, nothing special."
]
```

```python
# Detect sentiment for all of them
batch_result = comprehend.batch_detect_sentiment(TextList=reviews, LanguageCode="en")
```

```python
# Print each review with its sentiment
for item in batch_result["ResultList"]:
    print(reviews[item["Index"]], "->", item["Sentiment"])
```

## Step 6. Amazon Translate (CONVERT language)

Translates text between 75+ languages. Use: multilingual websites, chat support, reviews.

```python
# Step 6. Amazon Translate (CONVERT language)
# Connect to Translate
translate = boto3.client("translate", region_name=REGION)
```

### 6.1 English to Hindi

```python
# Translate
result = translate.translate_text(
    Text="Welcome to the world of AI.",
    SourceLanguageCode="en",
    TargetLanguageCode="hi"
)
```

```python
# Print the translation
print(result["TranslatedText"])
```

### 6.2 Auto-detect the source language

```python
# Let AWS detect the language, translate to English
result = translate.translate_text(
    Text="Bonjour, comment allez-vous?",
    SourceLanguageCode="auto",
    TargetLanguageCode="en"
)
```

```python
# Print what it detected and the English text
print("Detected:", result["SourceLanguageCode"])
print("English:", result["TranslatedText"])
```

### 6.3 One sentence into many languages

```python
# Loop over the language codes
for language_code in ["hi", "ta", "te", "fr", "de", "ja"]:
    result = translate.translate_text(
        Text="Good morning, how are you?",
        SourceLanguageCode="en",
        TargetLanguageCode=language_code
    )
    print(language_code, "->", result["TranslatedText"])
```

## Step 7. Amazon Textract (READ: documents)

Reads printed text, handwriting, forms and tables from images and PDFs. Better than simple OCR because it keeps the structure. Use: invoices, receipts, ID cards, bank forms.

```python
# Step 7. Amazon Textract (READ: documents)
# Connect to Textract
textract = boto3.client("textract", region_name=REGION)
```

### 7.1 All text, line by line (invoice PDF)

```python
# Read the invoice (JPG, PNG or 1-page PDF)
with open(DATA + "invoice.pdf", "rb") as f:
    document_bytes = f.read()
```

```python
# Extract the text
result = textract.detect_document_text(Document={"Bytes": document_bytes})
```

```python
# Print every LINE
for block in result["Blocks"]:
    if block["BlockType"] == "LINE":
        print(block["Text"])
```

### 7.2 Handwriting

```python
# Read the handwritten note
with open(DATA + "handwritting_notes.png", "rb") as f:
    note_bytes = f.read()
```

```python
# Extract the text
result = textract.detect_document_text(Document={"Bytes": note_bytes})
```

```python
# Print each line (TextType says PRINTED or HANDWRITING)
for block in result["Blocks"]:
    if block["BlockType"] == "LINE":
        print(block["Text"], "|", block.get("TextType", ""), "|", round(block["Confidence"]), "%")
```

### 7.3 Forms (key : value) and tables

```python
# Read the scanned form
with open(DATA + "scanned_form.jpg", "rb") as f:
    form_bytes = f.read()
```

```python
# Analyse FORMS and TABLES
result = textract.analyze_document(
    Document={"Bytes": form_bytes},
    FeatureTypes=["FORMS", "TABLES"]
)
```

```python
# A dictionary to find any block by its Id
blocks_by_id = {block["Id"]: block for block in result["Blocks"]}
```

```python
# A helper that joins the words inside a block
def get_text(block):
    words = []
    for relationship in block.get("Relationships", []):
        if relationship["Type"] == "CHILD":
            for child_id in relationship["Ids"]:
                child = blocks_by_id[child_id]
                if child["BlockType"] == "WORD":
                    words.append(child["Text"])
    return " ".join(words)
```

```python
# Print each form field as key : value
for block in result["Blocks"]:
    if block["BlockType"] == "KEY_VALUE_SET" and "KEY" in block.get("EntityTypes", []):
        key = get_text(block)
        value = ""
        for relationship in block.get("Relationships", []):
            if relationship["Type"] == "VALUE":
                value = get_text(blocks_by_id[relationship["Ids"][0]])
        print(key, ":", value)
```

```python
# Count the tables
tables = [block for block in result["Blocks"] if block["BlockType"] == "TABLE"]
print("Tables found:", len(tables))
```

### 7.4 Invoice fields (vendor, total, date)

```python
# Use the ready-made invoice reader
result = textract.analyze_expense(Document={"Bytes": document_bytes})
```

```python
# Print each summary field
for expense_doc in result["ExpenseDocuments"]:
    for field in expense_doc["SummaryFields"]:
        name  = field["Type"]["Text"]
        value = field["ValueDetection"]["Text"]
        print(name, ":", value)
```

## Step 8. Amazon Transcribe (LISTEN: speech to text)

Turns audio (mp3, wav, mp4, flac) into text. Use: meeting notes, call-centre analytics, subtitles. It reads audio from **S3**, so we upload `speech.mp3` (made by Polly in Step 4) first.

```python
# Step 8. Amazon Transcribe (LISTEN: speech to text)
# Import tools
import time
import json
```

```python
# A bucket name (must be unique in the world: change it!)
BUCKET = "replace-with-your-globally-unique-bucket-name"
```

```python
# Connect to S3
s3 = boto3.client("s3", region_name=REGION)
```

```python
# Create the bucket (run once, skip if it exists)
s3.create_bucket(
    Bucket=BUCKET,
    CreateBucketConfiguration={"LocationConstraint": REGION}
)
```

```python
# Upload the audio
s3.upload_file("speech.mp3", BUCKET, "audio/speech.mp3")
```

```python
# Connect to Transcribe
transcribe = boto3.client("transcribe", region_name=REGION)
```

```python
# A unique job name
job_name = "demo-job-" + str(int(time.time()))
```

```python
# Start the job (use hi-IN for Hindi audio)
transcribe.start_transcription_job(
    TranscriptionJobName=job_name,
    Media={"MediaFileUri": f"s3://{BUCKET}/audio/speech.mp3"},
    MediaFormat="mp3",
    LanguageCode="en-US",
    OutputBucketName=BUCKET,
    OutputKey=f"transcripts/{job_name}.json"
)
```

```python
# Wait until it finishes (about 15 to 60 seconds)
while True:
    job = transcribe.get_transcription_job(TranscriptionJobName=job_name)
    status = job["TranscriptionJob"]["TranscriptionJobStatus"]
    print("Status:", status)

    if status in ["COMPLETED", "FAILED"]:
        break

    time.sleep(5)
```

```python
# Read the text
if status == "COMPLETED":
    obj = s3.get_object(Bucket=BUCKET, Key=f"transcripts/{job_name}.json")
    transcript_data = json.loads(obj["Body"].read())
    print(transcript_data["results"]["transcripts"][0]["transcript"])
else:
    print(job["TranscriptionJob"].get("FailureReason", "Transcription failed"))
```

## Step 9. Amazon Lex V2 (CHAT: chatbot)

Same technology as Alexa. Main ideas:

| Term | Meaning |
|---|---|
| Bot | the chatbot |
| Intent | what the user wants, e.g. BookHotel |
| Utterances | example sentences, e.g. "I want to book a hotel" |
| Slots | details to collect (city, date, nights) |
| Fulfilment | the final reply or a Lambda function |

**First, in the AWS Console:** Amazon Lex, Create bot, Start with an example (BookTrip), Build. Then copy the Bot ID. The test alias id is `TSTALIASID`. If Lex is not offered in `ap-southeast-2` for your account, create the bot in `us-east-1` and change `LEX_REGION`.

```python
# Step 9. Amazon Lex V2 (CHAT: chatbot)
# Your bot details (replace the placeholders)
LEX_REGION = REGION
BOT_ID     = "REPLACE_WITH_YOUR_BOT_ID"
ALIAS_ID   = "TSTALIASID"
LOCALE     = "en_US"
```

```python
# Connect to the Lex runtime
lex = boto3.client("lexv2-runtime", region_name=LEX_REGION)
```

```python
# A function that sends one message and prints the bot reply
def chat(message, session_id="user-1"):
    response = lex.recognize_text(
        botId=BOT_ID,
        botAliasId=ALIAS_ID,
        localeId=LOCALE,
        sessionId=session_id,
        text=message
    )

    for item in response.get("messages", []):
        print("Bot:", item["content"])
```

```python
# Talk to the bot (run after you set BOT_ID)
chat("I want to book a hotel")
chat("Sydney")
chat("tomorrow")
```

## Step 10. Mini project: Hindi review to English, sentiment, spoken reply

Translate + Comprehend + Polly together.

```python
# Step 10. Mini project: Hindi review to English, sentiment, spoken reply
# A Hindi review
review_hi = "यह कोर्स बहुत अच्छा है, मुझे बहुत कुछ सीखने को मिला।"
```

```python
# Step 1: Hindi to English
english = translate.translate_text(
    Text=review_hi,
    SourceLanguageCode="hi",
    TargetLanguageCode="en"
)["TranslatedText"]
print("English:", english)
```

```python
# Step 2: find the sentiment
sentiment = comprehend.detect_sentiment(Text=english, LanguageCode="en")["Sentiment"]
print("Sentiment:", sentiment)
```

```python
# Step 3: choose a reply
reply = "Thank you for your feedback!" if sentiment == "POSITIVE" else "Sorry, we will improve."
```

```python
# Step 4: speak the reply
audio_response = polly.synthesize_speech(Text=reply, OutputFormat="mp3", VoiceId="Joanna")
```

```python
# Save and play it
with open("reply.mp3", "wb") as f:
    f.write(audio_response["AudioStream"].read())

display(Audio("reply.mp3"))
```

## Quick reference

| Service | What it does | Boto3 call |
|---|---|---|
| Rekognition | image and face analysis | `rekognition.detect_labels()` |
| Polly | text to speech | `polly.synthesize_speech()` |
| Comprehend | text analysis (NLP) | `comprehend.detect_sentiment()` |
| Translate | language translation | `translate.translate_text()` |
| Textract | text, forms, tables | `textract.analyze_document()` |
| Transcribe | speech to text | `transcribe.start_transcription_job()` |
| Lex V2 | chatbot | `lexv2-runtime.recognize_text()` |
| S3 | file storage | `s3.upload_file()` |
| Lambda | serverless code | `lambda.invoke()` |

Memory aid: Rekognition = see, Polly = speak, Transcribe = listen, Comprehend = understand text, Textract = read documents, Translate = convert language, Lex = chat, Bedrock = generate with foundation models, SageMaker = build, train and deploy ML models.

## Step 11. EC2, networking and Lambda (concepts, simple)

**Launch an EC2 server (console):** EC2, Launch instance, pick a name and an AMI (Ubuntu), pick an instance type, create a key pair (keep the `.pem` safe), choose a Security Group with only the ports you need, Launch.

**Connect and run an app (terminal, not Python):**

```bash
chmod 400 my-key.pem
ssh -i my-key.pem ubuntu@YOUR_EC2_PUBLIC_IP
```

```bash
sudo apt update
sudo apt install -y python3-pip python3-venv git
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open inbound port `8000` only for your own IP while testing. For production use a reverse proxy and HTTPS.

| Idea | In one line |
|---|---|
| Security Group | a firewall for one server; allow-rules only; ports SSH 22, HTTP 80, HTTPS 443; never open SSH or database ports to `0.0.0.0/0` |
| VPC | your own private network in a Region; has subnets, an Internet Gateway and route tables; use more than one Availability Zone |
| Load Balancer | spreads traffic: ALB = HTTP/HTTPS (layer 7), NLB = TCP/UDP (layer 4) |
| Auto Scaling | a Launch Template plus a group with min, desired and max servers; pattern: Users, ALB, Target Group, EC2 servers |
| Lambda | runs your code on an event with no server to manage |

## Step 12. Lambda: write and call a function

```python
# Step 12. Lambda: write and call a function
# The function (this is the code you paste in the Lambda console)
import json

def lambda_handler(event, context):
    name = event.get("name", "World")

    return {
        "statusCode": 200,
        "body": json.dumps({"message": f"Hello, {name}!"})
    }
```

```python
# Test it here, no AWS needed
print(lambda_handler({"name": "Ajeetkumar"}, None))
```

```python
# Connect to Lambda
lambda_client = boto3.client("lambda", region_name=REGION)
```

```python
# Call your real function (create it in the console first, then remove the #)
# response = lambda_client.invoke(
#     FunctionName="YOUR_LAMBDA_FUNCTION_NAME",
#     Payload=json.dumps({"name": "Ajeetkumar"})
# )
# print(response["Payload"].read().decode("utf-8"))
```

## Step 13. IAM permissions and common errors

The user behind your keys needs permission for each service:

- Rekognition: `rekognition:DetectLabels`, `DetectFaces`, `CompareFaces`
- Polly: `polly:SynthesizeSpeech`, `DescribeVoices`
- Comprehend: the `comprehend:Detect...` actions
- Translate: `translate:TranslateText`
- Textract: `textract:DetectDocumentText`, `AnalyzeDocument`, `AnalyzeExpense`
- Transcribe: `transcribe:StartTranscriptionJob`, `GetTranscriptionJob`
- S3: upload, read, list and delete on your bucket
- Lex: `lex:RecognizeText`
- Lambda: `lambda:InvokeFunction`

**AccessDeniedException** means permission is missing. Check the IAM policy, permissions boundary and organization policies (SCPs). An SCP deny cannot be fixed by adding an IAM allow; ask your AWS administrator.

**Service not available / resource not found:** check the Region, the resource ids, and that the Lex bot is built.

## Step 14. Cleanup (when you are finished)

Delete only what you created for this exercise. Rekognition, Textract, Comprehend, Translate, Polly cost per call and leave nothing behind. Transcribe jobs and S3 files stay, so delete them. Lex bot: AWS Console, Amazon Lex, select the bot, Delete. EC2: stop or terminate the instance.

```python
# Step 14. Cleanup (when you are finished)
# Delete the Transcribe job
transcribe.delete_transcription_job(TranscriptionJobName=job_name)
```

```python
# CAUTION: delete every file in the practice bucket
response = s3.list_objects_v2(Bucket=BUCKET)

for item in response.get("Contents", []):
    s3.delete_object(Bucket=BUCKET, Key=item["Key"])
```

```python
# Delete the bucket
s3.delete_bucket(Bucket=BUCKET)
```

---

## Checklist

- [ ] Upload the notebook and the `data/` folder to Colab
- [ ] Install boto3
- [ ] Add the two keys to Colab Secrets
- [ ] Set the Region and check the identity (Step 2)
- [ ] Run one service at a time and read the output
- [ ] Change `BUCKET` before the Transcribe step
- [ ] Create the Lex bot in the console before Step 9
- [ ] Clean up and check your AWS costs

## Notes

- AWS screens, prices, voices and Region support change. Check the AWS documentation before use.
- Some services may need a different Region in your account.
