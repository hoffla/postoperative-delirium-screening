def compare_posteriors(reference, alternative, bin_hours):
    keys = ["patient_id", "bin_index"]
    if bin_hours == 1:
        keys = ["patient_id", "pod_day"]
        reference = reference.groupby(keys, as_index=False)["p_D"].mean()
        alternative = alternative.groupby(keys, as_index=False)["p_D"].mean()
    z = reference.merge(
        alternative,
        on=keys,
        suffixes=("_ref", "_alt"),
        validate="one_to_one",
        how="outer",
        indicator=True,
    )
    if not z["_merge"].eq("both").all():
        raise ValueError("Non-matching sensitivity comparison keys")
    subsets = {"all": z} if bin_hours == 1 else {"all": z, "measured": z.loc[z["O_bin_ref"].eq(1)]}
    return [
        {
            "subset": name,
            "n": len(subset),
            "correlation": subset["p_D_ref"].corr(subset["p_D_alt"]),
            "mean_absolute_difference": (subset["p_D_ref"] - subset["p_D_alt"]).abs().mean(),
        }
        for name, subset in subsets.items()
    ]
