import numpy as np


# Define your MyLinearModel class here!
class MyLinearModel:
    def __init__(self, add_constant=True):
        self.add_constant = add_constant
        self.coefficients = None
        self.standard_errors = None
        self.r_squared = None

    def fit(self, X, y):
        """Fits the linear model to the predictors and outcome"""

        if self.add_constant:
            X = np.insert(X, 0, 1, axis=1)

        # create transposed X matrix
        T = np.transpose(X)

        # Fit/assign coefficients
        XtX_inv = np.linalg.inv(T @ X)
        self.coefficients = XtX_inv @ T @ y

        # standard errors
        resid = y - X @ self.coefficients
        self.SSR = np.transpose(resid) @ resid
        n, k = X.shape
        s2 = self.SSR / (n - k)
        self.standard_errors = np.sqrt(np.diag(s2 * XtX_inv))

        # r-squared = 1 - SSR / TSS
        self.TSS = np.sum((y - np.mean(y)) ** 2)
        self.r_squared = 1 - self.SSR / self.TSS

        return self.coefficients

    def predict(self, X_test):
        """Predicts outcomes based on fitted model"""

        # confirm .fit has run
        if self.coefficients is None:
            raise ValueError("Call fit(X,y) first.")

        # add constants if necessary
        if self.add_constant:
            X_test = np.insert(X_test, 0, 1, axis=1)

        # predict y
        return X_test @ self.coefficients


# Code in this block only runs when you run this file directly.
# It does not run when someone (like the autograder!) imports
# MyLinearModel from this file, so this is where the code you
# write to test your model should go.
if __name__ == "__main__":
    import numpy.random as npr

    npr.seed(42)
    n = 1_000

    # Three columns — one constant and two random variables.
    sample_X = npr.normal(size=(n, 2))
    sample_1X = np.column_stack([np.ones(n), sample_X])

    # The coefficients I'm using
    sample_betas = np.array([2.0, -1.5, 7])

    # generate my y
    sample_y = sample_1X @ sample_betas + npr.normal(scale=1.0, size=n)
    first_test = MyLinearModel()
    first_test.fit(sample_X, sample_y)
    print(f"Coefficients: {first_test.coefficients}")
    print(f"SE: {first_test.standard_errors}")
    print(f"R^2: {first_test.r_squared}")

    # comparing to statsmodel
    import statsmodels.api as sm

    sm_results = sm.OLS(sample_y, sample_1X).fit()

    assert np.allclose(
        first_test.coefficients, sm_results.params
    ), "Coefficients don't match"
    assert np.allclose(
        first_test.standard_errors, sm_results.bse
    ), "Standard errors don't match"
    assert np.isclose(
        first_test.r_squared, sm_results.rsquared
    ), "R-squared doesn't match"
    print("The models match!")

    # verify predict
    y_hat = first_test.predict(sample_X)

    # RMSE: should be close to 1
    rmse = np.sqrt(np.mean((sample_y - y_hat) ** 2))
    print(f"RMSE: {rmse}")

    # average residual: should be close to 0
    print(f"Mean residual: {np.mean(sample_y - y_hat)}")

    # Exercise 9: add_constant = False
    ex9 = MyLinearModel(add_constant=False)
    ex9.fit(sample_1X, sample_y)
    ex9.predict(sample_1X)
    print(f"Coefficients: {ex9.coefficients}")
    print(f"SE: {ex9.standard_errors}")
    print(f"R^2: {ex9.r_squared}")

    assert np.allclose(ex9.coefficients, sm_results.params), "Coefficients don't match"
    assert np.allclose(
        ex9.standard_errors, sm_results.bse
    ), "Standard errors don't match"
    assert np.isclose(ex9.r_squared, sm_results.rsquared), "R-squared doesn't match"
    print("`add_constant = False` works!")

    pass
