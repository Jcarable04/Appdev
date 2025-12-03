import os
import json
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from sqlalchemy import desc
import json
# === IMPORT ML MODEL ===
from ml_model import process_crop_image, predict_best_crop

# -------------------- INIT APP --------------------
app = Flask(__name__)
app.secret_key = os.urandom(24)

# Update DB URI as needed
app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+pymysql://root:@localhost/farmdb'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

UPLOAD_FOLDER = "static/uploads"
AI_IMAGE_FOLDER = "static/ai_uploads"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['AI_IMAGE_FOLDER'] = AI_IMAGE_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(AI_IMAGE_FOLDER, exist_ok=True)

db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"

# -------------------- MODELS --------------------
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    role = db.Column(db.String(50), nullable=False)

    def is_active(self): return True
    def get_id(self): return str(self.id)
    def is_authenticated(self): return True
    def is_anonymous(self): return False

class Farmer(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(150), nullable=False)
    barangay = db.Column(db.String(150), nullable=False)
    municipality = db.Column(db.String(150), nullable=False)
    contact = db.Column(db.String(50))
    land_area = db.Column(db.Float)
    crop_type = db.Column(db.String(100))
    created_by = db.Column(db.Integer, db.ForeignKey('user.id'))
    created_at = db.Column(db.DateTime, default=db.func.now())

class CalamityReport(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    farmer_id = db.Column(db.Integer, db.ForeignKey('farmer.id'))
    calamity_type = db.Column(db.String(150), nullable=False)
    damage_level = db.Column(db.String(100), nullable=False)
    description = db.Column(db.Text)
    image_path = db.Column(db.String(300))
    reported_by = db.Column(db.Integer, db.ForeignKey('user.id'))
    reported_at = db.Column(db.DateTime, default=db.func.now())
    predicted_result = db.Column(db.Text)

class CropRecommendation(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    farmer_id = db.Column(db.Integer, db.ForeignKey('farmer.id'))
    recommended_crop = db.Column(db.String(100), nullable=False)
    predicted_by = db.Column(db.Integer, db.ForeignKey('user.id'))
    created_at = db.Column(db.DateTime, default=db.func.now())

# -------------------- LOGIN MANAGER --------------------
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# -------------------- ROUTES --------------------
@app.route('/')
def home():
    return redirect(url_for('login'))

# -------------------- REGISTER --------------------
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        role = request.form.get('role')

        if not username or not password or not role:
            flash("Please fill out all fields.", "danger")
            return redirect(url_for('register'))

        if User.query.filter_by(username=username).first():
            flash("Username already exists!", "danger")
            return redirect(url_for('register'))

        hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')
        db.session.add(User(username=username, password=hashed_password, role=role))
        db.session.commit()

        flash("Registration successful!", "success")
        return redirect(url_for('login'))

    return render_template('register.html')

# -------------------- LOGIN --------------------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        user = User.query.filter_by(username=username).first()
        if user and bcrypt.check_password_hash(user.password, password):
            login_user(user)
            # Redirect by role
            if user.role == "super admin":
                return redirect(url_for('dashboard_PAGO'))
            if user.role == "admin":
                return redirect(url_for('dashboard_MAO'))
            return redirect(url_for('dashboard_staff'))

        flash("Invalid credentials", "danger")
        return redirect(url_for('login'))

    return render_template('login.html')

# -------------------- LOGOUT --------------------
@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash("Logged out", "success")
    return redirect(url_for('login'))

# -------------------- DASHBOARDS --------------------
@app.route('/dashboard/PAGO')
@login_required
def dashboard_PAGO():
    # Only super admin can access
    if current_user.role != "super admin":
        flash("Access denied!", "danger")
        return redirect(url_for('login'))

    # Query all calamity reports with farmer info
    reports = (
        CalamityReport.query
        .join(Farmer, CalamityReport.farmer_id == Farmer.id)
        .add_columns(
            Farmer.name.label("farmer_name"),
            CalamityReport.image_path,
            CalamityReport.predicted_result,
            CalamityReport.calamity_type,
            CalamityReport.damage_level,
            CalamityReport.description,
            CalamityReport.id
        )
        .order_by(desc(CalamityReport.id))  # latest first
        .all()
    )

    # Deserialize predicted_result JSON for each report
    reports_data = []
    for r in reports:
        try:
            result = json.loads(r.predicted_result)
        except Exception:
            result = {}
        reports_data.append({
            "id": r.id,
            "farmer_name": r.farmer_name,
            "image_path": r.image_path,
            "calamity_type": r.calamity_type,
            "damage_level": r.damage_level,
            "description": r.description,
            "recoverable": result.get("recoverable"),
            "advice": result.get("advice", []),
            "recommended_crops": result.get("recommended_crops", [])
        })

    return render_template('dashboard_PAGO.html', reports=reports_data)
@app.route('/dashboard/MAO')
@login_required
def dashboard_MAO():
    if current_user.role != "admin":
        flash("Access denied!", "danger")
        return redirect(url_for('login'))

    farmers = Farmer.query.all()
    predictions = CropRecommendation.query.join(Farmer).add_columns(
        Farmer.name.label("farmer_name"),
        CropRecommendation.recommended_crop,
        CropRecommendation.created_at
    ).all()
    return render_template('dashboard_MAO.html', farmers=farmers, predictions=predictions)

@app.route('/dashboard/staff')
@login_required
def dashboard_staff():
    if current_user.role != "staff":
        flash("Access denied!", "danger")
        return redirect(url_for('login'))
    return render_template('dashboard_staff.html')

# -------------------- ADD FARMER --------------------
@app.route('/farmer/add', methods=['GET', 'POST'])
@login_required
def add_farmer():
    if current_user.role not in ["super admin", "admin"]:
        flash("Access denied!", "danger")
        return redirect(url_for('login'))

    if request.method == 'POST':
        name = request.form.get('name')
        barangay = request.form.get('barangay')
        municipality = request.form.get('municipality')
        contact = request.form.get('contact')
        land_area = request.form.get('land_area')
        crop_type = request.form.get('crop_type')

        if not name or not barangay or not municipality:
            flash("Required fields missing!", "danger")
            return redirect(url_for('add_farmer'))

        db.session.add(Farmer(
            name=name, barangay=barangay, municipality=municipality,
            contact=contact, land_area=land_area, crop_type=crop_type,
            created_by=current_user.id
        ))
        db.session.commit()

        return redirect(url_for('dashboard_MAO' if current_user.role == "admin" else 'dashboard_PAGO'))

    return render_template('farmer_form.html')

# -------------------- DAMAGE DATASET LOOKUP --------------------
# values come from your CSV: flattened, shallow_flooding, dry, mudslide, prolonged_flooding
damage_dataset_recoverable = {
    "flattened": "recoverable",
    "shallow_flooding": "recoverable",
    "dry": "not_recoverable",
    "mudslide": "not_recoverable",
    "prolonged_flooding": "not_recoverable"
}

# map damage level strings -> numeric severity used by model
damage_level_map = {
    "Mild": 1,
    "Moderate": 2,
    "Severe": 3,
}

# -------------------- PREDICT DAMAGE (upload + ML + overrides) --------------------
@app.route('/predict_damage', methods=['GET', 'POST'])
@login_required
def predict_damage():
    # only admin allowed
    if current_user.role != "admin":
        flash("Access denied!", "danger")
        return redirect(url_for('login'))

    farmers = Farmer.query.all()

    # Example dropdown values from CSV or static list
    soil_types = ["sandy", "loam", "clay", "silt"]
    seasons = ["dry", "wet", "rainy", "summer"]

    # Advice lookup per damage type
    damage_advice = {
        "flattened": [
            "Remove debris",
            "Support damaged crops",
            "Apply fertilizer",
            "Monitor growth"
        ],
        "shallow_flooding": [
            "Drain excess water",
            "Apply nitrogen fertilizer",
            "Replant missing patches"
        ],
        "dry": [
            "Irrigate soil",
            "Mulch to retain moisture",
            "Consider drought-resistant crops"
        ],
        "mudslide": [
            "Remove mud debris",
            "Check soil stability",
            "Replant on stable areas"
        ],
        "prolonged_flooding": [
            "Improve drainage",
            "Test soil nutrient levels",
            "Delay planting until soil recovers"
        ]
    }

    if request.method == "POST":
        file = request.files.get("image")
        if not file or file.filename == "":
            flash("Please upload an image.", "danger")
            return redirect(url_for('predict_damage'))

        farmer_id = request.form.get('farmer_id')
        damage_type = request.form.get('damage_type')  # flattened, dry, shallow_flooding, etc.
        calamity_type = request.form.get('calamity_type')
        damage_level = request.form.get('damage_level')
        description = request.form.get('description')

        # validate damage_type
        if not damage_type or damage_type not in damage_dataset_recoverable:
            flash("Please select a valid damage type.", "danger")
            return redirect(url_for('predict_damage'))

        # Save uploaded file
        filename = file.filename.replace(" ", "_")
        save_path = os.path.join(app.config["AI_IMAGE_FOLDER"], filename)
        file.save(save_path)
        image_path = f"ai_uploads/{filename}"

        # Prepare inputs for ML
        numeric_data = {
            "severity": damage_level_map.get(damage_level, 1),
            "land_area_ha": float(request.form.get('land_area') or 1.0),
            "avg_temp_C": float(request.form.get('avg_temp_C') or 28.0),
            "annual_rainfall_mm": float(request.form.get('annual_rainfall_mm') or 1200.0)
        }

        csv_class_label = "Recoverable" if damage_dataset_recoverable.get(damage_type) == "recoverable" else "Not Recoverable"
        categorical_data = {
            "soil_type": request.form.get('soil_type') or "unknown",
            "season": request.form.get('season') or "unknown",
            "calamity_type": calamity_type or "unknown",
            "class": csv_class_label
        }

        # Run ML model
        try:
            prediction = process_crop_image(save_path, numeric_data, categorical_data)
        except Exception as e:
            flash(f"Model error: {e}", "danger")
            return redirect(url_for('predict_damage'))

        # Force metadata
        prediction["damage_type"] = damage_type
        prediction["damage_level"] = damage_level
        prediction["calamity_type"] = calamity_type

        # Determine recoverable or not
        ds_flag = damage_dataset_recoverable.get(damage_type, "not_recoverable")
        advice_for_type = damage_advice.get(damage_type, ["Follow general recovery steps"])
        
        if ds_flag == "recoverable" and damage_level in ["Mild", "Moderate"]:
            # Recoverable path
            prediction["recoverable"] = True
            prediction["confidence"] = 0.92
            prediction["advice"] = advice_for_type
            prediction["recommended_crops"] = []
        else:
            # Not recoverable
            prediction["recoverable"] = False
            try:
                prediction["confidence"] = float(prediction.get("confidence", 0.4))
            except:
                prediction["confidence"] = 0.4
            prediction["advice"] = advice_for_type
            prediction["recommended_crops"] = []

        # Save report
        report = CalamityReport(
            farmer_id=farmer_id,
            calamity_type=calamity_type or "",
            damage_level=damage_level or "",
            description=description or "",
            image_path=image_path,
            reported_by=current_user.id,
            predicted_result=json.dumps(prediction)
        )
        db.session.add(report)
        db.session.commit()

        # Recoverable -> show only advice
        if prediction.get("recoverable"):
            actions = prediction.get("advice", [])
            return render_template("damage_result.html", result=prediction, actions=actions, image=image_path)

        # Not recoverable -> show recommend crop form
        return render_template(
            "recommend_crop_form.html",
            farmer_id=farmer_id,
            image=image_path,
            result=prediction,
            soil_types=soil_types,
            seasons=seasons
        )

    # GET -> show form
    return render_template("predict_damage.html", farmers=farmers)
# -------------------- RECOMMEND CROP (handle submission from recommend_crop_form) --------------------
@app.route('/recommend_crop', methods=['GET', 'POST'])
@login_required
def recommend_crop():
    # Only admin allowed
    if current_user.role != "admin":
        flash("Access denied!", "danger")
        return redirect(url_for('login'))

    soil_types = ["Sandy", "Loam", "Clay", "Silt"]
    seasons = ["Dry", "Wet", "Rainy", "Summer"]

    if request.method == "POST":
        soil_type = request.form.get('soil_type')
        season = request.form.get('season')
        farmer_id = request.form.get('farmer_id')  # optional if you want to save to DB

        if not soil_type or not season:
            flash("Please select both soil type and season.", "danger")
            return redirect(url_for('recommend_crop'))

        # Simple crop recommendation logic based on soil_type and season
        crop_options = {
            "sandy": {"dry": ["Corn", "Millet"], "wet": ["Rice"], "rainy": ["Rice", "Vegetables"], "summer": ["Soybean"]},
            "loam": {"dry": ["Wheat", "Corn"], "wet": ["Rice"], "rainy": ["Rice", "Vegetables"], "summer": ["Maize"]},
            "clay": {"dry": ["Peanut", "Sorghum"], "wet": ["Rice"], "rainy": ["Rice", "Sugarcane"], "summer": ["Cotton"]},
            "silt": {"dry": ["Barley"], "wet": ["Rice"], "rainy": ["Rice", "Vegetables"], "summer": ["Corn"]}
        }

        recommended_crops = crop_options.get(soil_type.lower(), {}).get(season.lower(), ["Rice", "Corn"])

        # Optional: save recommendation to DB if farmer_id is provided
        if farmer_id:
            recommendation = CropRecommendation(
                farmer_id=farmer_id,
                recommended_crop=", ".join(recommended_crops),
                predicted_by=current_user.id
            )
            db.session.add(recommendation)
            db.session.commit()

        return render_template(
            "recommend_crop_result.html",
            soil_type=soil_type,
            season=season,
            recommended_crops=recommended_crops
        )

    # GET -> show form
    return render_template(
        "recommend_crop_form.html",
        soil_types=soil_types,
        seasons=seasons
    )

# -------------------- SERVE IMAGE FILES --------------------
@app.route('/ai_uploads/<filename>')
def ai_uploaded_file(filename):
    return send_from_directory(app.config["AI_IMAGE_FOLDER"], filename)

# -------------------- RUN APP --------------------
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
        print("Database Ready!")
    app.run(debug=True)