# Optional extension; requires objects from core blocks 01-23, working keras3 backend.
# Use the same outer split. Run only when environment is configured.

# === D1 | Optional actual deep learning: environment and inner validation ===
# install.packages("keras3")
# keras3::install_keras(backend="tensorflow") # run once if needed
library(keras3)
keras3::set_random_seed(2026)
set.seed(2026)
inner_sp <- initial_split(train_raw,prop=.8,strata=diabetes)
inner_train <- training(inner_sp); inner_valid <- testing(inner_sp)
pr_deep <- prep(rec,training=inner_train)
dtr <- bake(pr_deep,new_data=inner_train)
dva <- bake(pr_deep,new_data=inner_valid)
dte <- bake(pr_deep,new_data=test_raw)
xtr <- as.matrix(select(dtr,-diabetes)); ytr <- as.numeric(dtr$diabetes=="pos")
xva <- as.matrix(select(dva,-diabetes)); yva <- as.numeric(dva$diabetes=="pos")
xte <- as.matrix(select(dte,-diabetes))
print(dim(xtr)); print(dim(xva)); print(dim(xte))

# === D2 | Train a true two-hidden-layer ReLU network ===
deep <- keras_model_sequential(input_shape=c(ncol(xtr))) |>
  layer_dense(units=16,activation="relu") |>
  layer_dropout(rate=.2) |>
  layer_dense(units=8,activation="relu") |>
  layer_dense(units=1,activation="sigmoid")
deep |> compile(optimizer=optimizer_adam(learning_rate=.001),
                loss="binary_crossentropy",metrics=c("accuracy"))
deep |> summary()
early <- callback_early_stopping(monitor="val_loss",patience=20,restore_best_weights=TRUE)
history <- deep |> fit(xtr,ytr,validation_data=list(xva,yva),
                       epochs=250,batch_size=32,callbacks=list(early),verbose=2)
plot(history)

# === D3 | Evaluate the predeclared deep model on the same outer holdout ===
pdeep <- as.numeric(predict(deep,xte))
stopifnot(length(pdeep)==nrow(test_raw),all(is.finite(pdeep)),all(pdeep>=0 & pdeep<=1))
tibble(auc=roc_auc_vec(test_raw$diabetes,pdeep,event_level="first"),
       pr_auc=pr_auc_vec(test_raw$diabetes,pdeep,event_level="first"),
       brier=mean((as.numeric(test_raw$diabetes=="pos")-pdeep)^2),
       log_loss=mean(-log(pmax(1e-15,if_else(test_raw$diabetes=="pos",pdeep,1-pdeep)))))
