import cv2
import numpy as np
import tensorflow as tf
import preprocess
import segment
import database

def correct_plate_string(raw_prediction):
    # Helps convert common mistakes.
    letter_to_digit = {'O': '0', 'I': '1', 'B': '8', 'S': '5', 'Z': '2', 'Q': '0', 'G': '6', 'T': '1'}
    digit_to_letter = {'0': 'O', '1': 'I', '8': 'B', '5': 'S', '2': 'Z', '6': 'G'}
    
    plate = list(raw_prediction)
    if len(plate) < 9: 
        return raw_prediction # Plate too short, return raw

    # Determine Plate Type based on the first character
    # If the first char is a digit , it's DD LL DDDD L(L) type plate
    is_type1_plate = plate[0].isdigit() or plate[0] in letter_to_digit

    if is_type1_plate:
        # Format: DD LL DDDD L(L)
        for i in range(len(plate)):
            if i in [0, 1, 4, 5, 6, 7]:
                if plate[i] in letter_to_digit: plate[i] = letter_to_digit[plate[i]]
            elif i in [2, 3, 8, 9]:
                if plate[i] in digit_to_letter: plate[i] = digit_to_letter[plate[i]]
                
    else:
        # Format: LL DD LL DDDD
        for i in range(len(plate)):
            # The last 4 are always digits
            if i >= len(plate) - 4:
                if plate[i] in letter_to_digit: plate[i] = letter_to_digit[plate[i]]
            # The first two are always letters
            elif i in [0, 1]:
                if plate[i] in digit_to_letter: plate[i] = digit_to_letter[plate[i]]
            # Middle characters (can be 1 or 2 letters)
            elif i in [2, 3]: # Typically digits
                if plate[i] in letter_to_digit: plate[i] = letter_to_digit[plate[i]]
            else: # Typically letters
                if plate[i] in digit_to_letter: plate[i] = digit_to_letter[plate[i]]

    return "".join(plate)


def load_emnist_mapping(mapping_file_path):
    mapping = {}
    with open(mapping_file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                class_index = int(parts[0])
                ascii_code = int(parts[1])
                if class_index <= 35:
                    mapping[class_index] = chr(ascii_code)
    return mapping

def get_vehicle_number(image_path, mapping_file_path, model):
    img, imgBinary = preprocess.clean_image(image_path)
    sorted_characters, bounding_boxes = segment.extract_character_images(img, imgBinary)
    
    debug_img = img.copy()
    for (x, y, w, h) in bounding_boxes:
        cv2.rectangle(debug_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
    cv2.imshow("Detected Characters", debug_img)
    cv2.imshow("Binary Plate", imgBinary)
    cv2.waitKey(1) 
    
    emnist_mapping = load_emnist_mapping(mapping_file_path)
    raw_vehicle_number = ""

    for char_matrix in sorted_characters:
        model_input = char_matrix.reshape(1, 28, 28, 1).astype('float32') / 255.0
        predictions = model.predict(model_input, verbose=0)
        predicted_index = np.argmax(predictions, axis=1)[0]
        predicted_char = emnist_mapping.get(predicted_index, "?")
        raw_vehicle_number += predicted_char
        
    final_vehicle_number = correct_plate_string(raw_vehicle_number)
    
    return final_vehicle_number, raw_vehicle_number


    
if __name__ == "__main__":

    image_path = r"C:\TanX\Upskill Boi\code\openCV\number_plate.png"
    mapping_path = r"C:\Users\bajor\Desktop\OCR\data\emnist-byclass-mapping.txt"
    model_path = "models/best_emnist_cnn.keras"
    
    print(">>> Loading Model")
    my_trained_model = tf.keras.models.load_model(model_path)
    print(">>> Model Loaded Successfully.\n")
    
    try:
        final_plate, raw_plate = get_vehicle_number(image_path, mapping_path, my_trained_model)
        print(f">>>> Raw CNN Output:    {raw_plate}")
        print(f">>>> Corrected Output:  {final_plate}\n")
        

        print(">>> Querying Database")
        db_result = database.lookup_vehicle(final_plate)
        
        if db_result["found"]:
            print(">>>> VEHICLE MATCH FOUND\n")
            print(f" Owner  : {db_result['owner']}")
            print(f" Model  : {db_result['model']} ({db_result['age']} years old)")
            
            if db_result['status'] == "Reported_Stolen":
                print(f" STATUS : ALARM - {db_result['status'].upper()}")
            else:
                print(f" STATUS : {db_result['status']}")
        else:
            print(f">>>> {db_result['message']}")
            
    except Exception as e:
        print(f"Error: {e}")

    cv2.waitKey(0)
    cv2.destroyAllWindows()
