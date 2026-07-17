
import streamlit as st
import pandas as pd
import pickle
from sklearn.tree import DecisionTreeClassifier

# --- Load the trained model --- 
with open('model/titanic_model.pkl', 'rb') as file:
    model = pickle.load(file) 
st.title('Titanic survival prediction app')
st.success("Enter passenger details below :")
# --- Input Features for Titanic Model ---
pclass = st.selectbox('Passenger Class (Pclass)', [1, 2, 3]) # Default to 3rd class
sex = st.selectbox('Sex', ['male', 'female'])
age = st.number_input('Age',min_value= 0, max_value=100, value=25)
sibsp = st.number_input('Number of Siblings/Spouses Aboard (SibSp)', min_value=0, max_value=10,value= 0)
parch = st.number_input('Number of Parents/Children Aboard (Parch)', min_value=0, max_value=10, value=0)
fare = st.number_input('Fare (Ticket Price)', min_value=0.0, value=10.0)
embarked = st.selectbox('Embarked', ['C', 'Q', 'S']) # C=Cherbourg, Q=Queenstown, S=Southampton

# --- Preprocess inputs to match model training --- 
# (Using LabelEncoder mappings from the training script)
sex = 0 if sex == 'female' else 1 # Assuming male=0, female=1 as per common encoding

# Embarked: C=0, Q=1, S=2 (based on common LabelEncoder output for ['C', 'Q', 'S'])
embarked_mapping = {'C': 0, 'Q': 1, 'S': 2}
embarked = embarked_mapping[embarked] 

# --- Create button for prediction ---
if st.button('predict'):
    data = pd.DataFrame({
      'Pclass': [pclass],
       'Sex':[sex],
       'Age':[age],
       'SibSp':[sibsp],
      'Parch':[parch],
       'Fare':[fare],
       'Embarked':[embarked],
    })
    prediction = model.predict(data)
    if prediction[0] == 1:
        st.success('passenger survived')
    else:
        st.error('passenger did not survived')
