"""Download the public review dataset and build reviews.csv (all English reviews).

Source: https://zenodo.org/records/11066414 (listed under the MIT License)
"""
import glob
import urllib.request
import zipfile

import pandas as pd

URL = "https://zenodo.org/records/11066414/files/dataset.zip?download=1"


def build(frames):
    df = pd.concat(frames, ignore_index=True).dropna(subset=["data"])
    df["text"] = df["data"].astype(str).str.strip()
    df = df[df["text"] != ""].drop_duplicates(subset="text")
    # 0 = problem, 1 = feature request, 2 = irrelevant (problem wins over feature)
    df["label"] = 2
    df.loc[df["feature_request"] == 1, "label"] = 1
    df.loc[df["problem_report"] == 1, "label"] = 0
    return df[["text", "label"]]


def main():
    urllib.request.urlretrieve(URL, "dataset.zip")
    zipfile.ZipFile("dataset.zip").extractall("reviews_data")
    paths = glob.glob("reviews_data/dataset/for_classification/*.en.csv")
    df = build([pd.read_csv(p) for p in paths])
    df.to_csv("reviews.csv", index=False)
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()
