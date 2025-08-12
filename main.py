from src.load_data import load_data
from src.cleaning import data_cleaning
from src.transformation import encoding, scalling
from src.splitting import train_test_split
from src.training  import training
from utils.utils import save_model
# from prediction import pre
from utils.utils import model_load
from utils.utils import r2_score

data=load_data(r"C:\Users\ifra\Desktop\linear regression model\artifacts\raw.csv")
data=data_cleaning(data)
print("cleaning")
data = encoding(data)
print("encoding")
x = data.drop(columns="Price")  
y = data["Price"]
x_train, x_test, y_train, y_test = train_test_split(x,y,train_size=0.8,test_size=0.2)
print("spliting")
x_train_scalling, x_test_scalling = scalling(x_train, x_test)
print("scaling")
# print(data)
model = training(x_train,y_train)
print("taining")
save_model(model)
model = model_load(r"models\model.pkl")
prediction = model.predict(x_test)
print(prediction)
score = r2_score(y_test,prediction)
print(score)



