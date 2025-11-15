import pandas as pd
from scipy import stats


def calc_p_value(fp, ts='one-sided', df_type='Welch', confidence_level=0.995):
    """
    Calculates the p-value (Welch or Conservative)
    :param fp: file path
    :param ts: 'two-sided' or 'one-sided'
    :param df_type: 'Welch' or 'Conservative'
    :param confidence_level: confidence level
    :return: formatted p-value string
    """
    if df_type not in ['Welch', 'Conservative']:
        raise ValueError(f"Invalid df_type: {df_type} - should be 'Welch' or 'Conservative'")

    df = pd.read_csv(fp, sep=',', header=0, index_col=0)

    # Sample sizes
    n1 = df.loc['ssize', 'g1']
    n2 = df.loc['ssize', 'g2']
    # Standard deviations
    s1 = df.loc['sd', 'g1']
    s2 = df.loc['sd', 'g2']
    # Difference of the means
    diff = df.loc['mean', 'g1'] - df.loc['mean', 'g2']

    # Standard error
    se = (s1**2 / n1 + s2**2 / n2)**0.5

    # t-statistic
    t_stat = diff / se

    # Degrees of freedom
    if df_type == 'Conservative':
        df_val = min(n1, n2) - 1
        print(f"CI: {diff} +- {stats.t.ppf(confidence_level, df_val) * se}")
    else:  # Welch
        df_val = ((s1**2/n1 + s2**2/n2)**2) / ((s1**2/n1)**2 / (n1-1) + (s2**2/n2)**2 / (n2-1))
        print(f"CI: {diff} +- {stats.t.ppf(confidence_level, df_val) * se}")

    # p-value
    if ts == 'two-sided':
        p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df_val))
    else:  # one-sided
        p_value = stats.t.sf(t_stat, df_val)

    return f"{round(p_value, 6)} by {df_type} df calculation"


# Example
filepath = "Data.csv"
ts = 'one-sided'
df_method = 'Welch'
conf_level = 0.995
print(f"p-value: {calc_p_value(filepath, ts, df_method, conf_level)}")
