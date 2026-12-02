import numpy as np
import pandas as pd
import re

def parse_torque(raw_str):
  torque, torque_rpm = np.nan, np.nan
  if pd.isna(raw_str):
    return pd.Series([torque, torque_rpm])
  regex_digit = r'\d+(?:[.,]\d+)?'
  normal_str = raw_str.lower()
  matches = re.findall(regex_digit, normal_str)
  numbers = [s.replace(",", "") for s in matches]
  numbers = list(map(float, numbers))
  parts = re.findall(r'nm|kgm|rpm', normal_str)

  if len(parts) == 0:
    if len(numbers) == 2:
      torque, torque_rpm = numbers[0], numbers[1]
    elif len(numbers) >= 2:
      torque, torque_rpm = numbers[0], (numbers[2] + numbers[1]) / 2
  else:
    if not numbers:
        return pd.Series([torque, torque_rpm])
    if "kgm" in parts and "nm" not in parts:
        torque = numbers[0] * 9.80665
    else:
        torque = numbers[0]
    if len(numbers) > 1:
      if len(numbers) > 2:
          if "nm" in parts and "kgm" in parts:
            torque_rpm = numbers[-1]
          elif "+/-" in normal_str:
            torque_rpm = numbers[1]
          else:
            torque_rpm = (numbers[1] + numbers[2]) / 2

      else:
          torque_rpm = numbers[1]

  return pd.Series([torque, torque_rpm])


def preprocess(df, models):
    """Transform raw car records into the fitted Ridge feature space."""
    df = df.copy().reset_index(drop=True)

    for col in ["mileage", "engine", "max_power"]:
        df[col] = df[col].map(lambda x: str(x).split(" ")[0], na_action="ignore")

    df[["torque", "max_torque_rpm"]] = df["torque"].apply(parse_torque)

    cols = list(models["medians"])
    df[cols] = df[cols].replace("", np.nan).astype(float)
    df = df.fillna(models["medians"])
    df[["engine", "seats"]] = df[["engine", "seats"]].astype(int)
    df["brand"] = df["name"].map(lambda x: x.split(" ")[0])

    numeric = pd.DataFrame(
        models["scaler"].transform(df[models["num_features"]]),
        index=df.index,
    )
    numeric.columns = numeric.columns.astype(str)

    encoder = models["encoder"]
    categorical = pd.DataFrame(
        encoder.transform(df[models["cat_features"]]),
        columns=encoder.get_feature_names_out(models["cat_features"]),
        index=df.index,
    )

    features = pd.concat([numeric, categorical], axis=1)
    return features.loc[:, models["feature_names"]]


def predict(df, models):
    """Predict selling prices from raw car records."""
    return models["model"].predict(preprocess(df, models))