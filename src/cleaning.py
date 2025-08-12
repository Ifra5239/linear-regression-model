from utils.utils import cpu, Gpu

def data_cleaning(load_data):
    load_data = load_data.dropna()
    load_data = load_data.drop_duplicates()
    load_data = load_data.drop(columns="Unnamed: 0")

    load_data["Ram"] = load_data["Ram"].str.replace("GB", "")
    load_data["Ram"] = load_data["Ram"].astype(int)

    load_data["Weight"] = load_data["Weight"].str.replace("kg", "")
    load_data["Weight"] = load_data["Weight"].astype(float)

    load_data = load_data.drop(columns="Memory")

    load_data["ScreenResolution"] = load_data["ScreenResolution"].str.extract(r'(\d+x\d+)')
    load_data[["width", "Height"]] = load_data["ScreenResolution"].str.split("x", expand=True)
    load_data = load_data.drop(columns="ScreenResolution")

    load_data["Height"] = load_data["Height"].astype(int)
    load_data["width"] = load_data["width"].astype(int)

    load_data["Cpu"] = load_data["Cpu"].apply(cpu)
    load_data["Gpu"] = load_data["Gpu"].apply(Gpu)

    for x in load_data["Cpu"]:
        if "i5" in x:
            load_data["Cpu"] = load_data["Cpu"].replace(x, "i5")
        elif "i7" in x:
            load_data["Cpu"] = load_data["Cpu"].replace(x, "i7")
        elif "i3" in x:
            load_data["Cpu"] = load_data["Cpu"].replace(x, "i3")
        else:
            load_data["Cpu"] = load_data["Cpu"].replace(x, "others")

    for i in load_data["Gpu"]:
        if "Intel" in i:
            load_data["Gpu"] = load_data["Gpu"].replace(i, "Intel")
        elif "AMD" in i:
            load_data["Gpu"] = load_data["Gpu"].replace(i, "AMD")
        else:
            load_data["Gpu"] = load_data["Gpu"].replace(i, "others")

    return load_data

