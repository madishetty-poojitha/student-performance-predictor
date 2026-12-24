# Student Performance Predictor

A machine learning project that predicts a student's final grade (G3, out of 20) from study habits, absences, past failures, support, and earlier grades.

Built step by step as my first real AI/ML project.

## Dataset

- UCI Student Performance dataset (Mathematics course file, `student-mat.csv`)
- 395 students, 33 columns
- Source: https://archive.ics.uci.edu/dataset/320/student+performance
- Target column: `G3` (final grade, 0–20)

## What I did

1. Loaded and inspected the data in Google Colab using Pandas.
2. Checked for missing values and duplicate rows (none found).
3. Explored the data with Matplotlib and Seaborn charts.
4. Selected 19 input features and converted yes/no columns to 1/0.
5. Split the data into training (316 students) and test (79 students) sets.
6. Trained and compared Linear Regression and Random Forest using scikit-learn.
7. Checked feature importance and actual vs predicted grades.
8. Built a Streamlit app where a user enters student details and gets a predicted final grade.

## Key findings

- Earlier grades are strongly related to the final grade: G2 correlation with G3 is 0.90 and G1 is 0.80.
- More past failures are linked with lower final grades (correlation -0.36). Average G3 is 11.25 with 0 failures and 5.69 with 3 failures.
- More study time is linked with slightly higher grades.
- Absences have a very weak correlation with G3 in this dataset (0.03).
- A group of students has G3 = 0, which makes prediction harder for those students.

## Results

Test set performance:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 1.41 | 2.18 | 0.767 |
| Random Forest | 1.05 | 1.72 | 0.855 |

Random Forest performed better, with an average prediction error of about 1.05 grade points. G2 was the most important feature (importance 0.786), followed by absences (0.117).

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tools used

Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Streamlit, Google Colab, Git/GitHub.

## Limitations

- Small dataset (395 students) from Portuguese secondary schools, so results may not generalise to other students.
- Earlier grades, especially G2, strongly influence the prediction, so the model is most useful after earlier grades are known.
- Students with G3 = 0 are harder to predict.
