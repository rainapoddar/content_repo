import streamlit as st

st.title("🏋️ Fitness Coach Bot")

# Fitness Goal Tracking
if "goal" not in st.session_state:
    st.session_state.goal = ""

# User Input
weight = st.number_input("Enter your weight (kg)", min_value=1.0)
height = st.number_input("Enter your height (meters)", min_value=0.1)

# Fitness Goal
goal = st.selectbox(
    "Select Your Fitness Goal",
    ["Weight Loss", "Weight Gain", "Muscle Building", "Stay Fit"]
)

st.session_state.goal = goal

# BMI Calculation
if st.button("Calculate BMI"):

    bmi = weight / (height ** 2)

    st.subheader(f"Your BMI is: {bmi:.2f}")

    # BMI Category
    if bmi < 18.5:
        category = "Underweight"
        exercises = [
            "Push-ups",
            "Squats",
            "Light Weight Training"
        ]

    elif bmi < 25:
        category = "Normal Weight"
        exercises = [
            "Running",
            "Cycling",
            "Yoga"
        ]

    elif bmi < 30:
        category = "Overweight"
        exercises = [
            "Walking",
            "Cycling",
            "Swimming"
        ]

    else:
        category = "Obese"
        exercises = [
            "Brisk Walking",
            "Light Cardio",
            "Swimming"
        ]

    st.success(f"Category: {category}")

    # Exercise Suggestions
    st.subheader("🏃 Suggested Exercises")
    for exercise in exercises:
        st.write("✅", exercise)

# Healthy Habits
st.subheader("🥗 Healthy Habits")

habits = [
    "Drink 2-3 liters of water daily",
    "Sleep 7-8 hours",
    "Eat more fruits and vegetables",
    "Avoid junk food",
    "Exercise at least 30 minutes daily"
]

for habit in habits:
    st.write("✔️", habit)

# Goal Tracking
st.subheader("🎯 Current Fitness Goal")
st.info(st.session_state.goal)

# Motivational Message
st.subheader("💪 Motivation")
st.write("Small progress every day leads to big results!")
