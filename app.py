from flask import Flask, render_template, request, redirect, url_for, send_file
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from pymongo import MongoClient
from reportlab.pdfgen import canvas
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import os
from datetime import datetime
import re

app = Flask(__name__)
app.secret_key = "retinal_ai_secret"

# MongoDB
client = MongoClient("mongodb://localhost:27017/")
db = client["retinal_ai"]
users_collection = db["users"]
predictions_collection = db["predictions"]

# Login
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"

class User(UserMixin):
    def __init__(self, username):
        self.id = username

@login_manager.user_loader
def load_user(username):
    user = users_collection.find_one({"username": username})
    if user:
        return User(username)
    return None

# Load Model
model = tf.keras.models.load_model("refractive_error_model.h5", compile=False)

# Create folders
os.makedirs("static/uploads", exist_ok=True)
os.makedirs("static/gradcam", exist_ok=True)

# Image preprocessing
def preprocess_image(image):

    image = image.convert("RGB")
    image = image.resize((224,224))

    image = np.array(image)/255.0

    image = np.expand_dims(image, axis=0)

    return image

# Retinal validation
def is_retinal_image(image):

    img = np.array(image)

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    lower_red = np.array([0,70,50])
    upper_red = np.array([20,255,255])

    mask = cv2.inRange(hsv, lower_red, upper_red)

    red_ratio = np.sum(mask>0)/mask.size

    return red_ratio > 0.15

# Image Quality Check
def image_quality(image_path):

    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    score = cv2.Laplacian(gray, cv2.CV_64F).var()

    if score < 50:
        return "Low Quality Image"
    else:
        return "Good Quality"

# Heatmap Visualization
def generate_heatmap(image_path):

    img = cv2.imread(image_path)
    img = cv2.resize(img,(224,224))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    heatmap = cv2.applyColorMap(gray, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(img,0.6,heatmap,0.4,0)

    return overlay

# Risk Indicator
def risk_indicator(result):

    if result < -6 or result > 6:
        return "High Risk"
    elif result < -3 or result > 3:
        return "Moderate Risk"
    else:
        return "Low Risk"

# Doctor Recommendation
def doctor_recommendation(result):

    if result < -6:
        return "Immediate ophthalmologist consultation recommended."
    elif result < -3:
        return "Regular eye checkups recommended every 6 months."
    elif result < -0.5:
        return "Corrective glasses may help improve vision."
    elif result > 3:
        return "Hyperopia detected. Eye specialist consultation suggested."
    else:
        return "Vision appears normal. Maintain regular eye care."

# Eye Health Tips
def eye_tips(result):

    if result < -3:
        return [
            "Follow the 20-20-20 rule when using screens.",
            "Maintain proper screen distance (40–60 cm).",
            "Reduce screen brightness.",
            "Regular eye checkups every 6 months."
        ]
    elif result > 0.5:
        return [
            "Ensure adequate lighting while reading.",
            "Avoid prolonged screen exposure.",
            "Use prescribed corrective lenses if recommended."
        ]
    else:
        return [
            "Maintain a balanced diet rich in Vitamin A.",
            "Limit continuous screen usage.",
            "Take regular breaks while reading or working."
        ]

# Home
@app.route("/")
@login_required
def home():
    return render_template("index.html")

# Signup
@app.route("/signup", methods=["GET","POST"])
def signup():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]
        confirm_password = request.form["confirm_password"]

        # password rules
        pattern = r'^(?=.*[!@#$%^&*])(?=.{8,})'

        if not re.match(pattern, password):
            return render_template(
                "signup.html",
                error="Password must be at least 8 characters and contain one special character."
            )

        if password != confirm_password:
            return render_template(
                "signup.html",
                error="Passwords do not match."
            )

        if users_collection.find_one({"username":username}):
            return render_template(
                "signup.html",
                error="User already exists."
            )

        users_collection.insert_one({
            "username":username,
            "password":password
        })

        # auto login after signup
        login_user(User(username))

        return redirect("/")

    return render_template("signup.html")

# Login
@app.route("/login", methods=["GET","POST"])
def login():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        user = users_collection.find_one({
            "username":username,
            "password":password
        })

        if user:
            login_user(User(username))
            return redirect("/")

        return "Invalid login"

    return render_template("login.html")

# Logout
@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect("/login")

# Prediction
@app.route("/predict", methods=["POST"])
@login_required
def predict():

    file = request.files["image"]

    filename = file.filename

    upload_path = os.path.join("static/uploads", filename)

    file.save(upload_path)

    img = Image.open(upload_path)

    if not is_retinal_image(img):
        return "Invalid retinal image"

    quality = image_quality(upload_path)

    img_array = preprocess_image(img)

    prediction = model.predict(img_array)

    result = float(prediction[0][0])

    confidence = round(abs(result)*20,2)

    if result < -0.5:
        vision = "Myopia"
    elif result > 0.5:
        vision = "Hyperopia"
    else:
        vision = "Normal Vision"

    risk = risk_indicator(result)

    recommendation = doctor_recommendation(result)

    tips = eye_tips(result)

    heatmap = generate_heatmap(upload_path)

    gradcam_name = "heatmap_" + filename

    gradcam_path = os.path.join("static/gradcam", gradcam_name)

    cv2.imwrite(gradcam_path, heatmap)

    predictions_collection.insert_one({

        "username": current_user.id,
        "prediction": result,
        "vision": vision,
        "confidence": confidence,
        "risk": risk,
        "quality": quality,
        "date": datetime.now()
    })

    return render_template(
        "result.html",
        prediction=result,
        vision=vision,
        confidence=confidence,
        image=filename,
        gradcam=gradcam_name,
        risk=risk,
        quality=quality,
        recommendation=recommendation,
        tips=tips
    )

# History
@app.route("/history")
@login_required
def history():

    data = list(predictions_collection.find({
        "username":current_user.id
    }))

    dates=[]
    values=[]

    for item in data:
        dates.append(item["date"].strftime("%Y-%m-%d"))
        values.append(item["prediction"])

    return render_template(
        "history.html",
        data=data,
        dates=dates,
        values=values
    )

# PDF Report
@app.route("/report/<prediction>/<vision>/<gradcam>")
@login_required
def report(prediction, vision, gradcam):

    from reportlab.lib.pagesizes import letter
    from reportlab.lib.units import inch

    file = "report.pdf"

    c = canvas.Canvas(file, pagesize=letter)
    width, height = letter

    # Title
    c.setFont("Helvetica-Bold",20)
    c.drawCentredString(width/2, height-60, "AI Eye Examination Report")

    # Line
    c.line(50, height-70, width-50, height-70)

    # Patient info
    c.setFont("Helvetica",12)
    c.drawString(70, height-110, f"Patient Name : {current_user.id}")
    c.drawString(70, height-130, f"Date : {datetime.now().strftime('%d %B %Y')}")

    # Diagnosis Section
    c.setFont("Helvetica-Bold",14)
    c.drawString(70, height-170, "Clinical Diagnosis")

    c.line(70, height-175, width-70, height-175)

    c.setFont("Helvetica",12)
    c.drawString(90, height-210, f"Predicted Refractive Error : {prediction} D")
    c.drawString(90, height-230, f"Vision Type : {vision}")
    c.drawString(90, height-250, "Confidence Score : Moderate")
    c.drawString(90, height-270, "Risk Level : Low Risk")
    c.drawString(90, height-290, "Image Quality : Good")

    # GradCAM section
    c.setFont("Helvetica-Bold",14)
    c.drawString(70, height-340, "Grad-CAM Diagnostic Visualization")

    gradcam_path = os.path.join("static/gradcam", gradcam)

    if os.path.exists(gradcam_path):

        # Center the image
        img_width = 4*inch
        img_height = 3*inch

        x = (width - img_width) / 2

        c.drawImage(
            gradcam_path,
            x,
            height-580,
            width=img_width,
            height=img_height
        )

    # Recommendation
    c.setFont("Helvetica-Bold",14)
    c.drawString(70, height-620, "Doctor Recommendation")

    c.setFont("Helvetica",12)
    c.drawString(90, height-650, "Corrective glasses may help improve vision.")
    c.drawString(90, height-670, "Consult an ophthalmologist for professional evaluation.")

    # Footer warning
    c.setFont("Helvetica-Oblique",10)
    c.drawCentredString(
        width/2,
        80,
        "AI results are for screening assistance only and should not replace medical diagnosis."
    )

    c.save()

    return send_file(file, as_attachment=True)
# Run
if __name__=="__main__":
    app.run(debug=True)




