from sklearn.preprocessing import OneHotEncoder
import pandas as pd

def encoding(data):
    e = OneHotEncoder(handle_unknown="ignore")
    categorical_columns = ["Company",	"TypeName","Cpu","Gpu","OpSys"]
    encode=e.fit_transform(data[categorical_columns]).toarray()
    new_data = pd.DataFrame(encode, columns = e.get_feature_names_out(categorical_columns))
    new_df = pd.concat([data.drop(columns = categorical_columns).reset_index(drop=True), new_data.reset_index(drop =True)],axis = 1)
    return new_df


def scalling(a,b):
    from sklearn.preprocessing import StandardScaler
    x_train_numeric = a.select_dtypes(include=['float64',"int64"]).columns
    x_test_numeric =  b.select_dtypes(include=['float64',"int64"]).columns

    scallar=StandardScaler()

    x_train=scallar.fit_transform(a[x_train_numeric])
    x_test=scallar.fit_transform(b[x_test_numeric])
    return x_train , x_test