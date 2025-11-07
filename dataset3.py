
# Linear Regression (Simple) in Python

# Dataset: Age (x) and Salary (y, in thousands)
age = [25, 27, 27, 28, 29, 30, 29, 30, 35, 35, 48]
salary = [10, 15, 17, 17, 20, 25, 25, 20, 32, 35, 32]  # salary in thousands

# Compute mean
def mean(v):
    return sum(v) / len(v)

x_mean = mean(age)
y_mean = mean(salary)

# Compute slope (m) and intercept (c)
numerator = sum((age[i] - x_mean) * (salary[i] - y_mean) for i in range(len(age)))
denominator = sum((age[i] - x_mean) ** 2 for i in range(len(age)))

m = numerator / denominator
c = y_mean - m * x_mean

print(f"Linear Regression Equation: Salary = {m:.4f} * Age + {c:.4f}")

# Predict salary for a new age value
new_age = float(input("\nEnter new age: "))
predicted_salary = m * new_age + c
print(f"Predicted salary for Age {new_age} is: {predicted_salary:.2f}k")