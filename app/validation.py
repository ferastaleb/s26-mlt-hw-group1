"""Input validation (التحقق من صحة المدخلات) for the churn form.

validate_inputs() gets the values the user typed and returns a list of
error messages. An empty list means everything is OK.
"""


def validate_inputs(values):
    errors = []

    # 1. No field may be left empty (فارغ).
    for name, value in values.items():
        if value is None:
            errors.append(f"Please fill in **{name}**.")
    if errors:
        return errors  # stop here: the range checks need every number

    # 2. Numbers must be inside a sensible range (نطاق).
    if values["tenure"] < 0 or values["tenure"] > 72:
        errors.append("**tenure** must be between 0 and 72 months.")
    if values["MonthlyCharges"] < 18 or values["MonthlyCharges"] > 120:
        errors.append("**MonthlyCharges** must be between 18 and 120.")
    if values["TotalCharges"] < 0:
        errors.append("**TotalCharges** cannot be negative.")

    return errors
