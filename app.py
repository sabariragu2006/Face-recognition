import os
import pickle
import numpy as np
from flask import Flask, request, render_template, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image
import face_recognition

app = Flask(__name__)

# ---------- Config ----------
UPLOAD_FOLDER = "uploads"         # all reference images are stored here
EMBEDDINGS_FILE = "embeddings.pkl"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Global variable to store last matched name
last_matched_name = None

# ---------- Helper Functions ----------
def load_embeddings():
    """Load saved embeddings from pickle file"""
    if os.path.exists(EMBEDDINGS_FILE):
        with open(EMBEDDINGS_FILE, "rb") as f:
            return pickle.load(f)
    return {}

def save_embeddings(embeddings_dict):
    """Save embeddings dictionary to pickle file"""
    with open(EMBEDDINGS_FILE, "wb") as f:
        pickle.dump(embeddings_dict, f)

def extract_embedding_from_file(file_path):
    """Return first face embedding or None from file"""
    img = Image.open(file_path).convert("RGB")
    arr = np.array(img, dtype=np.uint8)
    encodings = face_recognition.face_encodings(arr)
    if not encodings:
        return None
    return encodings[0]

def extract_embedding_from_bytes(file_bytes):
    """Return first face embedding or None from in-memory bytes"""
    img = Image.open(file_bytes).convert("RGB")
    arr = np.array(img, dtype=np.uint8)
    encodings = face_recognition.face_encodings(arr)
    if not encodings:
        return None
    return encodings[0]

# ---------- Routes ----------

# Serve uploaded reference images
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

# Default login page
@app.route("/", methods=["GET"])
def home():
    return render_template("login.html")

# Webcam login
@app.route('/webcam-login', methods=['POST'])
def webcam_login():
    file = request.files.get('image')
    if not file:
        return jsonify({'status': 'error', 'message': 'No image received', 'match_found': False})

    # Extract embedding from webcam snapshot
    webcam_encoding = extract_embedding_from_bytes(file)
    if webcam_encoding is None:
        return jsonify({'status': 'error', 'message': 'No face detected', 'match_found': False})

    embeddings_dict = load_embeddings()
    tolerance = 0.6
    best_match = None
    best_distance = 1.0

    for fname, stored_encoding in embeddings_dict.items():
        distance = face_recognition.face_distance([stored_encoding], webcam_encoding)[0]
        print(f"Comparing with {fname}, distance={distance:.3f}")  # Debug log

        if distance < best_distance:
            best_distance = distance
            best_match = fname

    if best_match and best_distance <= tolerance:
        global last_matched_name
        last_matched_name = best_match
        return jsonify({
            'status': 'success',
            'match_found': True,
            'matched_name': best_match,
            'distance': float(best_distance),
            'webcam_embedding': webcam_encoding.tolist(),
            'stored_embedding': embeddings_dict[best_match].tolist(),
            'image_url': f"/uploads/{best_match}"
        })

    return jsonify({'status': 'error', 'message': 'No match found', 'match_found': False})


# ---------- List embeddings with delete ----------
@app.route("/list-embeddings")
def list_embeddings():
    embeddings_dict = load_embeddings()
    html = """
    <html>
    <head>
        <title>Saved Embeddings</title>
        <script>
        function deleteEmbedding(name) {
            if(confirm('Are you sure you want to delete ' + name + '?')) {
                fetch('/delete-embedding', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/x-www-form-urlencoded'},
                    body: 'name=' + encodeURIComponent(name)
                })
                .then(res => res.text())
                .then(msg => {
                    alert(msg);
                    location.reload();
                });
            }
        }
        </script>
    </head>
    <body>
    <h2>Saved Embeddings</h2>
    <table border="1" cellpadding="5">
        <tr>
            <th>Name/File</th>
            <th>Embedding Length</th>
            <th>First 5 Values</th>
            <th>Action</th>
        </tr>
    """
    for name, embedding in embeddings_dict.items():
        first_five = ", ".join([f"{v:.5f}" for v in embedding[:5]])
        html += f"""
        <tr>
            <td>{name}</td>
            <td>{len(embedding)}</td>
            <td>{first_five}</td>
            <td><button onclick="deleteEmbedding('{name}')">Delete</button></td>
        </tr>
        """
    html += """
    </table>
    </body>
    </html>
    """
    return html


@app.route("/upload-image", methods=["GET", "POST"])
def upload_image():
    if request.method == "POST":
        if "image" not in request.files:
            return "No file uploaded"

        file = request.files["image"]
        if file.filename == "":
            return "No file selected"

        embeddings_dict = load_embeddings()

        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        embedding = extract_embedding_from_file(filepath)
        if embedding is not None:
            embeddings_dict[filename] = embedding
            save_embeddings(embeddings_dict)
            return f"✅ Embedding saved for: {filename}"
        else:
            os.remove(filepath)  # cleanup if no face found
            return "❌ No valid face detected in the uploaded image"

    return render_template("upload.html")


# Dashboard
@app.route("/dashboard")
def dashboard():
    embeddings_dict = load_embeddings()
    return render_template(
        "dashboard.html",
        embeddings=embeddings_dict,
        matched_name=last_matched_name
    )

# Delete embedding
@app.route("/delete-embedding", methods=["POST"])
def delete_embedding():
    name = request.form.get("name")
    embeddings_dict = load_embeddings()
    if name in embeddings_dict:
        del embeddings_dict[name]
        save_embeddings(embeddings_dict)
        return f"Deleted embedding for {name}"
    else:
        return f"No embedding found for {name}"

# ---------- Run ----------
if __name__ == "__main__":
    app.run(debug=True)
