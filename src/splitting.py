from sklearn.model_selection import train_test_split

def price(data):
 X = data.drop(columns="Price")
 Y = data["Price"]
 return X,Y

def split(X,Y):
 x_train,x_test,y_train,y_test = train_test_split(X,Y,train_size=0.8,test_size=0.2)
