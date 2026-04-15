import os
import time
import torch
import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session
from super_image import EdsrModel

app = Flask(__name__)
app.secret_key = os.urandom(24)  # Required to use Flask sessions

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------------
# Load Model
# ----------------------------
print("Loading model...")
model = EdsrModel.from_pretrained('eugenesiow/edsr', scale=2).to(device)
model.load_state_dict(torch.load("final_edsr_model.pth", map_location=device))
model.eval()
print("Model Loaded Successfully")

# ----------------------------
# Tiled Super Resolution
# ----------------------------
def super_resolve_tiled(model, img, tile_size=128, scale=2):
    h, w, c = img.shape
    output = np.zeros((h * scale, w * scale, c), dtype=np.float32)

    for y in range(0, h, tile_size):
        for x in range(0, w, tile_size):
            tile = img[y:y+tile_size, x:x+tile_size]
            tile_h, tile_w, _ = tile.shape

            tile_tensor = torch.from_numpy(tile).permute(2,0,1).unsqueeze(0).to(device)

            with torch.no_grad():
                sr_tile = model(tile_tensor)

            sr_tile = sr_tile.squeeze(0).permute(1,2,0).cpu().numpy()
            output[
                y*scale : y*scale + tile_h*scale,
                x*scale : x*scale + tile_w*scale
            ] = sr_tile

    return output

# ----------------------------
# Flask Routes
# ----------------------------
@app.route("/")
def upload_page():
    return render_template("upload.html")

@app.route("/upload", methods=["POST"])
def process_upload():
    if 'image' not in request.files:
        return redirect(url_for('upload_page'))

    file = request.files['image']
    if file.filename == '':
        return redirect(url_for('upload_page'))

    if file:
        # Use timestamps to prevent overwriting files
        timestamp = int(time.time())
        input_filename = f"input_{timestamp}_{file.filename}"
        input_path = os.path.join(UPLOAD_FOLDER, input_filename)
        output_filename = f"output_{timestamp}.png"
        output_path = os.path.join(RESULT_FOLDER, output_filename)

        file.save(input_path)

        # Start timing
        start_time = time.time()

        img = cv2.imread(input_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = img.shape
        img = img.astype(np.float32) / 255.0

        sr_img = super_resolve_tiled(model, img)
        sr_img = np.clip(sr_img, 0, 1)
        sr_uint8 = (sr_img * 255).astype(np.uint8)
        sr_h, sr_w, _ = sr_uint8.shape

        cv2.imwrite(output_path, cv2.cvtColor(sr_uint8, cv2.COLOR_RGB2BGR))

        end_time = time.time()
        processing_time = round(end_time - start_time, 2)

        # Store results in session for the next page
        session['input_rel'] = f"uploads/{input_filename}"
        session['output_rel'] = f"results/{output_filename}"
        session['input_res'] = f"{w} x {h}"
        session['output_res'] = f"{sr_w} x {sr_h}"
        session['time_taken'] = processing_time

        return redirect(url_for('result_page'))

@app.route("/result")
def result_page():
    # Retrieve data from session
    input_image = session.get('input_rel')
    output_image = session.get('output_rel')
    input_res = session.get('input_res', 'N/A')
    output_res = session.get('output_res', 'N/A')
    time_taken = session.get('time_taken', 0)

    if not input_image or not output_image:
        return redirect(url_for('upload_page'))

    return render_template(
        "result.html",
        input_image=input_image,
        output_image=output_image,
        input_res=input_res,
        output_res=output_res,
        time_taken=time_taken
    )

# ----------------------------
# Run App
# ----------------------------
if __name__ == "__main__":
    app.run(debug=True)





# import os
# import time
# import torch
# import cv2
# import numpy as np
# from flask import Flask, render_template, request
# from super_image import EdsrModel

# app = Flask(__name__)

# UPLOAD_FOLDER = "static/uploads"
# RESULT_FOLDER = "static/results"

# os.makedirs(UPLOAD_FOLDER, exist_ok=True)
# os.makedirs(RESULT_FOLDER, exist_ok=True)

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # ----------------------------
# # Load Model
# # ----------------------------
# model = EdsrModel.from_pretrained('eugenesiow/edsr', scale=2).to(device)
# model.load_state_dict(torch.load("final_edsr_model.pth", map_location=device))
# model.eval()

# print("Model Loaded Successfully")


# # ----------------------------
# # Tiled Super Resolution
# # ----------------------------
# def super_resolve_tiled(model, img, tile_size=128, scale=2):

#     h, w, c = img.shape
#     output = np.zeros((h * scale, w * scale, c), dtype=np.float32)

#     for y in range(0, h, tile_size):
#         for x in range(0, w, tile_size):

#             tile = img[y:y+tile_size, x:x+tile_size]
#             tile_h, tile_w, _ = tile.shape

#             tile_tensor = torch.from_numpy(tile).permute(2,0,1).unsqueeze(0).to(device)

#             with torch.no_grad():
#                 sr_tile = model(tile_tensor)

#             sr_tile = sr_tile.squeeze(0).permute(1,2,0).cpu().numpy()

#             output[
#                 y*scale : y*scale + tile_h*scale,
#                 x*scale : x*scale + tile_w*scale
#             ] = sr_tile

#     return output


# # ----------------------------
# # Flask Route
# # ----------------------------
# @app.route("/", methods=["GET", "POST"])
# def index():

#     if request.method == "POST":

#         file = request.files["image"]

#         if file:

#             input_path = os.path.join(UPLOAD_FOLDER, file.filename)
#             output_path = os.path.join(RESULT_FOLDER, "output.png")

#             file.save(input_path)

#             # Start timing
#             start_time = time.time()

#             # Read image
#             img = cv2.imread(input_path)
#             img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

#             h, w, _ = img.shape

#             img = img.astype(np.float32) / 255.0

#             # Super Resolution
#             sr_img = super_resolve_tiled(model, img)

#             sr_img = np.clip(sr_img, 0, 1)

#             sr_uint8 = (sr_img * 255).astype(np.uint8)

#             # Output resolution
#             sr_h, sr_w, _ = sr_uint8.shape

#             # Save result
#             cv2.imwrite(output_path, cv2.cvtColor(sr_uint8, cv2.COLOR_RGB2BGR))

#             # End timing
#             end_time = time.time()
#             processing_time = round(end_time - start_time, 2)

#             return render_template(
#                 "index.html",
#                 input_image=input_path,
#                 output_image=output_path,
#                 input_res=f"{w} x {h}",
#                 output_res=f"{sr_w} x {sr_h}",
#                 time_taken=processing_time
#             )

#     return render_template("index.html")


# # ----------------------------
# # Run App
# # ----------------------------
# if __name__ == "__main__":
#     app.run(debug=True)