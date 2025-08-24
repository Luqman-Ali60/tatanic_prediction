from django.shortcuts import render

# Create your views here.
import joblib
from django.shortcuts import render

def predict_survival(request):
    result = None
    if request.method == 'POST':
        fare = float(request.POST['fare'])

        sex = int(request.POST['sex'])
        age = float(request.POST['age'])
        sibsp = int(request.POST['sibsp'])
        parch = int(request.POST['parch'])

        model = joblib.load('titanic_rf_model.pkl')  # Place this file near manage.py
        prediction = model.predict([[sex, age, sibsp, parch, fare]])

        result = "Survived" if prediction[0] == 1 else "Did Not Survive"

    return render(request, 'predictor/form.html', {'result': result})


