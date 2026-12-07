import cv2
from ultralytics import YOLO
import numpy as np
from sort import Sort
import os
from openpyxl import Workbook
from openpyxl.drawing.image import Image as OpenPyXLImage
import datetime
from openpyxl.styles import Alignment
import sched
import time
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image

def create_new_workbook():
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    excel_path = f"/Users/ajayprabhat/Downloads/ankura_new_training_sindhu/abcd/left_lane_data_{timestamp}.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "Left Lane"
    ws.append(["Site Name", "Device Name", "Camera ID", "Detected Time", "Vehicle Image", "License Plate Image",
               "License Plate Text"])

    # Apply alignment and text wrap to header
    for col in ws.iter_cols(min_row=1, max_row=1, min_col=1, max_col=7):
        for cell in col:
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)

    # Set column widths
    column_widths = [20, 20, 20, 20, 30, 30, 30]  # Example widths
    for i, column_width in enumerate(column_widths, start=1):
        ws.column_dimensions[chr(64 + i)].width = column_width

    return wb, ws, excel_path

def schedule_workbooks(scheduler, interval, create_func, args):
    wb, ws, path = create_func(*args)
    wb.save(path)
    scheduler.enter(interval, 1, schedule_workbooks, (scheduler, interval, create_func, args))

def set_cell_dimensions(worksheet, column, row, img_width, img_height):
    """Adjust Excel column width and row height to fit the image."""
    col_width = img_width / 7  # Convert pixels to Excel column width
    row_height = img_height * 0.75  # Convert pixels to Excel row height
    worksheet.column_dimensions[column].width = max(worksheet.column_dimensions[column].width if worksheet.column_dimensions[column].width else 0, col_width)
    worksheet.row_dimensions[row].height = max(worksheet.row_dimensions[row].height if worksheet.row_dimensions[row].height else 0, row_height)

def add_image_to_excel(worksheet, column, image_path, row):
    """Insert an image into an Excel cell and adjust cell dimensions."""
    img = OpenPyXLImage(image_path)
    img_width, img_height = img.width, img.height
    set_cell_dimensions(worksheet, column, row, img_width, img_height)
    img.anchor = f"{column}{row}"
    worksheet.add_image(img)

# Initialize TROCR OCR model
trocr_processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-stage1")
trocr_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-stage1")

def read_license_plate_trocr(image):
    """
    Read license plate text using TROCR.
    Converts the BGR image to RGB, then to a PIL image,
    and returns the decoded text.
    """
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    pixel_values = trocr_processor(images=pil_image, return_tensors="pt").pixel_values
    generated_ids = trocr_model.generate(pixel_values)
    text = trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return text

# Dictionary to track the number of frames for each vehicle
vehicle_frame_counter_left = {}
# Load the two models
car_model = YOLO("yolov8s.pt")  # Pre-trained YOLOv8s for car detection
plate_model = YOLO("/Users/ajayprabhat/Downloads/ankura_new_training_sindhu/runs/detect/train/weights/best.pt")  # Custom-trained license plate model

# Video input and output paths
input_video_path = "/Users/ajayprabhat/Downloads/ankura_new_training_sindhu/car1.mp4"
output_video_path = "/Users/ajayprabhat/Downloads/ankura_new_training_sindhu/runs/abcd/Processed_Output.mp4"

# Excel paths
timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
excel_path_left = f"/Users/ajayprabhat/Downloads/ankura_new_training_sindhu/abcd/left_lane_data_{timestamp}.xlsx"

# Image save directories
left_images_dir = "/Users/ajayprabhat/Downloads/ankura_new_training_sindhu/abcd/left_lane_images"
os.makedirs(left_images_dir, exist_ok=True)

# Set up scheduler to create new Excel workbooks every 300 seconds (5 minutes)
scheduler = sched.scheduler(time.time, time.sleep)
scheduler.enter(300, 1, schedule_workbooks, (scheduler, 300, create_new_workbook, []))
scheduler.run(blocking=False)

# Set up initial workbook
wb_left, ws_left, excel_path_left = create_new_workbook()

# Apply alignment and text wrap to header and set column widths
for col in ws_left.columns:
    for cell in col:
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
# Define site data
site_name = "Ankura Apartments"
device_name = "ALPR device"
camera_id = "cam27"

# Open the video file
cap = cv2.VideoCapture(input_video_path)
vehicles_tracker = Sort(max_age=10, min_hits=1)  # SORT tracker initialized
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

# Define polygon regions
polygon_1 = np.array([[17, 241], [214, 163], [305, 277], [64, 383]])  # Left Lane
polygons = [polygon_1]
polygon_names = ["Left Lane"]

# Processing loop
frame_count = 0
vehicle_count = {"left": 0}

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1

    # Draw the polygons on the frame
    for idx, (polygon, name) in enumerate(zip(polygons, polygon_names), start=1):
        color = (0, 0, 255) if idx == 1 else (255, 0, 0)
        cv2.polylines(frame, [polygon], isClosed=True, color=color, thickness=2)
        cv2.putText(frame, name, (polygon[0][0], polygon[0][1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Detect cars using the car model
    car_results = car_model(frame)[0]
    detections = []
    for car_idx, car_box in enumerate(car_results.boxes):
        x1, y1, x2, y2 = map(int, car_box.xyxy[0])
        car_confidence = car_box.conf[0]
        car_class_id = int(car_box.cls[0])  # Class ID for the detected object
        if car_confidence > 0.5 and car_class_id == 2:
            detections.append([x1, y1, x2, y2, car_confidence])

    # Update the tracker with new detections
    tracks = vehicles_tracker.update(np.array(detections) if detections else np.empty((0, 5)))

    # Process each track
    for track in tracks:
        x1, y1, x2, y2, track_id = map(int, track)
        bbox = (x1, y1, x2, y2)

        # Check which polygon the tracked car belongs to
        overlaps = [cv2.pointPolygonTest(polygon, ((x1 + x2) // 2, y2), False) for polygon in polygons]
        max_overlap_idx = np.argmax(overlaps)

        # Assign to polygon if valid
        if overlaps[max_overlap_idx] > 0:
            lane_name = polygon_names[max_overlap_idx]
            lane = "left" if lane_name == "Left Lane" else "right"
            image_dir = left_images_dir  # only left images defined in this code
            worksheet = ws_left

            if lane == "left":
                # Update the frame counter for the track_id
                if track_id not in vehicle_frame_counter_left:
                    vehicle_frame_counter_left[track_id] = 1  # Initialize counter
                else:
                    vehicle_frame_counter_left[track_id] += 1  # Increment counter

                # Save only on the second frame
                if vehicle_frame_counter_left[track_id] == 2:
                    vehicle_count[lane] += 1

                    # Save and process the car image
                    car_crop = frame[y1:y2, x1:x2]
                    car_image_name = f"frame{frame_count}_car{vehicle_count[lane]}_id{track_id}.jpg"
                    car_image_path = os.path.join(image_dir, car_image_name)
                    if car_crop.size > 0:
                        cv2.imwrite(car_image_path, car_crop)

                        # Define row_idx
                        row_idx = worksheet.max_row + 1
                        worksheet.cell(row=row_idx, column=1, value=site_name)
                        worksheet.cell(row=row_idx, column=2, value=device_name)
                        worksheet.cell(row=row_idx, column=3, value=camera_id)
                        worksheet.cell(row=row_idx, column=4, value=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
                        add_image_to_excel(worksheet, "E", car_image_path, row_idx)

                        # Detect and process license plates in the tracked car image
                        plate_results = plate_model(car_crop)[0]
                        for plate_idx, plate_box in enumerate(plate_results.boxes):
                            px1, py1, px2, py2 = map(int, plate_box.xyxy[0])
                            plate_confidence = plate_box.conf[0]
                            plate_label = plate_model.names[int(plate_box.cls[0])]

                            if plate_label == "licensePlate" and plate_confidence > 0.35:
                                plate_crop = car_crop[py1:py2, px1:px2]
                                plate_image_name = f"frame{frame_count}_plate{plate_idx + 1}_id{track_id}.jpg"
                                plate_image_path = os.path.join(image_dir, plate_image_name)
                                if plate_crop.size > 0:
                                    cv2.imwrite(plate_image_path, plate_crop)
                                    add_image_to_excel(worksheet, "F", plate_image_path, row_idx)
                                    # Use TROCR to read the license plate text
                                    license_text = read_license_plate_trocr(plate_crop)
                                    license_text = license_text.replace('B', '8').replace('I', '1')
                                    worksheet.cell(row=row_idx, column=7, value=license_text)

    # Write the frame to the output video
    out.write(frame)

    # Display the frame (optional)
    cv2.imshow("Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    wb_left.save(excel_path_left)

# Final save and clean-up
wb_left.save(excel_path_left)
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"Processed video saved at {output_video_path}")
print(f"Left lane data saved to {excel_path_left}")