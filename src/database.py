import pandas as pd

def lookup_vehicle(plate_string, csv_path="vehicle_database.csv"):
    try:
        # read data
        df = pd.read_csv(csv_path)
        
        # Clean the input to ensure it matches the database format
        clean_plate = plate_string.replace(" ", "").upper()
        
        # Search for the plate in the License_Plate column
        result = df[df['License_Plate'] == clean_plate]
        
        if not result.empty:
            owner = result.iloc[0]['Owner_Name']
            model = result.iloc[0]['Car_Model']
            age = result.iloc[0]['Vehicle_Age_Years']
            status = result.iloc[0]['Registration_Status']
            
            return {
                "found": True,
                "owner": owner,
                "model": model,
                "age": age,
                "status": status
            }
        else:
            return {"found": False, "message": "Vehicle not found in database."}
            
    except FileNotFoundError:
        return {"found": False, "message": "Database file not found."}