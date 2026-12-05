import rpy2.robjects as ro

import nudge

fit = ro.r('''
    lme4::lmer(Reaction ~ Days + (Days | Subject),
               data = lme4::sleepstudy, REML = FALSE)
''')
model = nudge.prepare_sensitivity_model(fit=fit)
target = model.target("fixed", "Days")
ranking = model.rank(target=target, keep=0.8, top=3)
change = model.weight_change(rows=ranking["row"].tolist(), keep=0.8)
prediction = model.effect(change, target=target)

print(ranking[["row", "predicted_change"]].to_string(index=False))
print(prediction[["baseline", "predicted_change", "predicted_value"]].to_string(index=False))
