# OPERATION_PhD: ISLR chapters 9 and 10 unified R lab
# Execute one numbered block at a time; blocks 01-20 use synthetic data.
# Blocks 21-33 require your own authorized diabetes.csv. See companion HTML.
# No actual model performance has been precomputed. R not executed in authoring environment.

# === 01 | R setup and learning contract ===
# Install once if needed; then load only the modeling packages. All synthetic exercises are safe to run before reading the private data. The seed controls the split and most fitting randomness; kernlab probability calibration can use randomness outside R’s seed.
# install.packages(c("tidymodels", "kernlab", "e1071", "nnet"))
library(tidymodels)
stopifnot(requireNamespace("kernlab", quietly=TRUE),
          requireNamespace("e1071", quietly=TRUE),
          requireNamespace("nnet", quietly=TRUE))
tidymodels_prefer()
set.seed(2026)

# === 02 | Shared foundation: matrices and weighted scores ===
# Rows are observations; columns are predictors. X %*% w gives one score per patient. plogis() applies the logistic sigmoid; sign() implements a raw linear SVM rule. Theory: shared primer.
X <- matrix(c(1, .5, -1, .5), nrow = 2, byrow = TRUE)
w <- c(1.2, .8)
b <- -.3
score <- drop(X %*% w + b)
data.frame(X, score, logistic_p = plogis(score), svm_sign = sign(score))
stopifnot(isTRUE(all.equal(score, c(1.3, -1.1))))

# === 03 | Scale, norm, labels and the loss functions ===
# Standardizing a feature uses a training mean and SD. The norm controls a margin’s geometric length. The ±1 encoding turns a score into a signed margin. Compare hinge loss with logistic loss on the same margins.
(150 - 120) / 30
sqrt(sum(c(2, 1)^2))
y01 <- c(1, 1, 0, 1)
t <- 2 * y01 - 1
f <- c(2, .5, .5, -.2)
m <- t * f
print(data.frame(t, f, m, hinge = pmax(0, 1 - m),
                 logloss = log1p(exp(-m))))

# === 04 | Chapter 9: solve the maximum margin by hand ===
# Theory 9F.1. In one dimension, the best threshold is halfway between the closest opposite-class points. Move one support point; predict the threshold before running.
x <- c(-2, -1, 1, 2)
t <- c(-1, -1, 1, 1)
a <- (max(x[t == -1]) + min(x[t == 1])) / 2
margin <- min(abs(x - a))
c(boundary = a, half_margin = margin)
plot(x, rep(0, 4), col = ifelse(t == 1, "steelblue", "tomato"),
     pch = 19, xlab = "x", ylab = "", yaxt = "n", ylim = c(-1, 1))
abline(v = c(-1, a, 1), lty = c(2, 1, 2))
x[3] <- .2
new_a <- (max(x[t == -1]) + min(x[t == 1])) / 2
c(boundary = new_a, half_margin = min(abs(x - new_a)))

# === 05 | Hyperplane score, signed distance and projection ===
# Theory 9F.2. The normal vector is perpendicular to the boundary. Calculate the closest point by subtracting f(x)w/||w||²; then verify its score is zero.
w <- c(2, 1); b <- -2; x <- c(2, 1)
f <- sum(w * x) + b
d <- f / sqrt(sum(w^2))
projection <- x - f * w / sum(w^2)
c(score = f, distance = d, projection)
stopifnot(abs(sum(w * projection) + b) < 1e-10)
c(rescaled_distance = (10 * f) / sqrt(sum((10 * w)^2)))

# === 06 | Soft margin: compare two candidate objectives ===
# Theory 9F.4. Compute the regularization term and hinge term independently. Cost C is the software penalty on violation, not the textbook slack budget.
x <- c(-2, -1, 1, 2, .5); t <- c(-1, -1, 1, 1, -1)
H1 <- sum(pmax(0, 1 - t * x))
H2 <- sum(pmax(0, 1 - t * (.5 * x)))
C <- c(.1, 1)
data.frame(cost = C, obj_w1 = .5 + C * H1,
           obj_w_half = .125 + C * H2)
stopifnot(H1 == 1.5, H2 == 2.25)

# === 07 | Fit an actual linear SVM and reconstruct its score ===
# Theory 9F.5 and 9.2. e1071 fits LIBSVM. Its binary score is SV dot x times signed coefficients minus rho. Check the sign against predicted factor levels; do not assume positive raw scores mean pos.
toy <- data.frame(x1 = c(-2,-1.3,-1,-.2,.15,1,1.4,2),
                  x2 = c(-1.5,-1,-.6,.7,-.4,.6,1.2,1.6),
                  y = factor(c("neg","neg","neg","pos","neg","pos","pos","pos")))
sv_lo <- e1071::svm(y ~ ., toy, kernel = "linear", cost = .1, scale = FALSE)
sv_hi <- e1071::svm(y ~ ., toy, kernel = "linear", cost = 10, scale = FALSE)
print(summary(sv_hi)); print(sv_hi$index)
par(mfrow = c(1,2)); plot(sv_lo, toy, x2 ~ x1); plot(sv_hi, toy, x2 ~ x1)
par(mfrow = c(1,1))
ww <- drop(t(sv_hi$SV) %*% sv_hi$coefs)
manual <- drop(as.matrix(toy[, c("x1","x2")]) %*% ww - sv_hi$rho)
pr <- predict(sv_hi, toy, decision.values = TRUE)
raw_score <- drop(attr(pr, "decision.values"))
print(data.frame(raw_score, manual, predicted = pr))
stopifnot(max(abs(manual - raw_score)) < 1e-5)
c(low_cost_SV = sv_lo$tot.nSV, high_cost_SV = sv_hi$tot.nSV)

# === 08 | Polynomial kernel: verify the feature-map identity ===
# Theory 9F.6–7. Explicit feature multiplication must give the same answer as (1+x·z)^2. A Gram matrix contains all pairwise kernel similarities.
x <- c(1,2); z <- c(2,0)
phi_x <- c(1, sqrt(2)*x, x[1]^2, sqrt(2)*prod(x), x[2]^2)
phi_z <- c(1, sqrt(2)*z, z[1]^2, sqrt(2)*prod(z), z[2]^2)
c(explicit = sum(phi_x*phi_z), kernel = (1+sum(x*z))^2)
stopifnot(abs(sum(phi_x*phi_z) - 9) < 1e-10)
Z <- rbind(x, z, c(0,1)); K <- (1 + Z %*% t(Z))^2
print(K); print(eigen(K, symmetric = TRUE)$values)

# === 09 | Radial kernel: gamma changes locality ===
# Theory 9F.7. Compute distance squared first. Vary gamma over fixed distances to see how similarity shrinks. A smaller coefficient gives a broader kernel.
x <- c(0,0); z <- c(1,1)
d2 <- sum((x-z)^2)
exp(-c(.1,2)*d2)
d <- seq(0,5,length.out=200)
plot(d, exp(-.1*d^2), type="l", lwd=2, ylim=c(0,1),
     xlab="Euclidean distance", ylab="RBF similarity")
lines(d, exp(-.5*d^2), col="steelblue", lwd=2)
lines(d, exp(-2*d^2), col="tomato", lwd=2)
legend("topright", c("gamma .1","gamma .5","gamma 2"),
       col=c("black","steelblue","tomato"), lty=1, bty="n")

# === 10 | Fit three SVMs on synthetic XOR; multiclass extension ===
# Theory 9.3–9.4. Same synthetic nonlinear task for linear, polynomial and radial SVM. A high training score illustrates flexibility, not generalization. A small iris example demonstrates multiclass voting (LIBSVM uses one-vs-one).
set.seed(10)
xy <- data.frame(x1 = runif(160,-1,1), x2 = runif(160,-1,1))
xy$y <- factor(ifelse(xy$x1*xy$x2 < 0, "pos", "neg"))
lx <- e1071::svm(y ~ ., xy, kernel="linear", cost=10, scale=FALSE)
px <- e1071::svm(y ~ ., xy, kernel="polynomial", degree=2,
                 gamma=1, coef0=1, cost=10, scale=FALSE)
rx <- e1071::svm(y ~ ., xy, kernel="radial", gamma=2, cost=10, scale=FALSE)
c(linear=mean(predict(lx,xy)==xy$y), poly=mean(predict(px,xy)==xy$y),
  radial=mean(predict(rx,xy)==xy$y))
par(mfrow=c(1,3)); plot(lx,xy,x2~x1); plot(px,xy,x2~x1); plot(rx,xy,x2~x1)
par(mfrow=c(1,1))
mc <- e1071::svm(Species ~ ., iris, kernel="linear", cost=1)
table(predict(mc, iris), iris$Species) # training demonstration only

# === 11 | Chapter 10: one neuron and its likelihood ===
# Theory 10F.1. A neuron with no hidden layer and sigmoid output is logistic regression. The negative log likelihood of a binary label is BCE.
x <- c(1,2); w <- c(.4,-.3); b <- .2; y <- 1
z <- sum(w*x)+b; p <- plogis(z)
loss <- -y*log(p)-(1-y)*log1p(-p)
c(z=z,p=p,bce=loss)
stopifnot(abs(loss-log(2)) < 1e-10)

# === 12 | Activation functions and their derivatives ===
# Theory 10.1. Sigmoid saturates and its derivative is small far from zero. ReLU is zero below zero and linear above. The derivative determines the gradient transmitted through a hidden unit.
z <- seq(-5,5,length.out=300); s <- plogis(z)
par(mfrow=c(1,2))
plot(z,s,type="l",lwd=2,ylim=c(0,5),ylab="activation")
lines(z,pmax(0,z),col="tomato",lwd=2)
legend("topleft",c("sigmoid","ReLU"),col=c("black","tomato"),lty=1,bty="n")
plot(z,s*(1-s),type="l",lwd=2,ylim=c(0,1),ylab="derivative")
lines(z,as.numeric(z>0),col="tomato",lwd=2)
par(mfrow=c(1,1))

# === 13 | Forward pass as a matrix; hidden features for XOR ===
# Theory 10F.3–4. Matrix rows are patients, columns are units. sweep adds each bias to the corresponding unit. A hand-designed ReLU network computes XOR.
X <- matrix(c(1,2,-1,1), nrow=2, byrow=TRUE)
W <- matrix(c(.5,-1,.25,.5), nrow=2, byrow=TRUE)
Z <- sweep(X %*% W, 2, c(0,.5), "+")
H <- pmax(Z, 0) # matrix is first argument, so dimensions are retained
P <- plogis(drop(H %*% c(1,-.5) + .1))
print(Z); print(H); print(P)
stopifnot(max(abs(P-plogis(c(.85,-.9)))) < 1e-10)
Xxor <- rbind(c(0,0),c(1,0),c(0,1),c(1,1))
s <- rowSums(Xxor); h1 <- pmax(0,s); h2 <- pmax(0,s-1)
print(data.frame(Xxor,h1,h2,p=plogis(4*h1-8*h2-2)))
# Now fit a small network on the synthetic XOR data from block 10.
set.seed(2026)
xor_nn <- nnet::nnet(y ~ ., data=xy, size=4, decay=.01,
                     maxit=1000, trace=FALSE)
set.seed(77)
xy_new <- data.frame(x1=runif(120,-1,1),x2=runif(120,-1,1))
xy_new$y <- factor(ifelse(xy_new$x1*xy_new$x2<0,"pos","neg"),
                   levels=levels(xy$y))
print(table(predict(xor_nn,xy_new,type="class"),xy_new$y))
print(xor_nn$convergence)

# === 14 | One gradient descent step; derive p−y ===
# Theory 10F.2. The derivative of BCE with respect to the logit is p−y. The gradient of each weight is this error times its input. Subtract the gradient times the learning rate.
x <- c(1,2); w <- c(.4,-.3); b <- .2; y <- 1
p <- plogis(sum(w*x)+b); L <- -log(p)
delta <- p-y; gw <- delta*x; gb <- delta
eta <- .1
w_new <- w-eta*gw; b_new <- b-eta*gb
p_new <- plogis(sum(w_new*x)+b_new)
c(old_loss=L, new_loss=-log(p_new), new_p=p_new)
print(w_new); stopifnot(-log(p_new) < L)

# === 15 | Hidden-layer backpropagation and finite differences ===
# Theory 10F.5. Compute all gradients using old weights. A centered finite difference independently checks the first hidden-weight derivative.
x <- c(1,2); a <- c(.2,.4); bh <- 0; v <- .5; bo <- -.5; y <- 1
q <- sum(a*x)+bh; h <- max(0,q); p <- plogis(v*h+bo)
do <- p-y; dh <- do*v*as.numeric(q>0)
ga <- dh*x; gbh <- dh; gv <- do*h; gbo <- do
print(c(ga,gbh,gv,gbo))
eps <- 1e-6
lp <- -log(plogis(v*max(0,sum((a+c(eps,0))*x)+bh)+bo))
lm <- -log(plogis(v*max(0,sum((a-c(eps,0))*x)+bh)+bo))
num <- (lp-lm)/(2*eps)
stopifnot(abs(num-ga[1]) < 1e-6)
eta <- .1; anew <- a-eta*ga; bhnew <- bh-eta*gbh
vnew <- v-eta*gv; bonew <- bo-eta*gbo
pnew <- plogis(vnew*max(0,sum(anew*x)+bhnew)+bonew)
c(old_loss=-log(p), new_loss=-log(pnew), analytic=ga[1], numerical=num)

# === 16 | Batch backprop: full matrix gradient and simultaneous update ===
# Theory 10F.6. The output residual is n×1, outer product with v is n×hidden. crossprod computes XᵀD. This is a full-batch gradient step with two synthetic patients, not an actual trained clinical network.
X <- matrix(c(1,2,-1,1),2,byrow=TRUE); Y <- matrix(c(1,0),2,1)
W <- matrix(c(.5,-1,.25,.5),2,byrow=TRUE); B <- c(0,.5)
v <- matrix(c(1,-.5),2,1); c0 <- .1
Z <- sweep(X%*%W,2,B,"+"); H <- pmax(Z,0); P <- plogis(H%*%v+c0)
D <- P-Y; DH <- (D%*%t(v))*(Z>0)
gv <- crossprod(H,D)/nrow(X); gc <- mean(D)
gW <- crossprod(X,DH)/nrow(X); gB <- colMeans(DH)
print(gW); print(dim(gW)); print(gB)
eta <- .1; W1 <- W-eta*gW; B1 <- B-eta*gB
v1 <- v-eta*gv; c1 <- c0-eta*gc
P1 <- plogis(pmax(sweep(X%*%W1,2,B1,"+"),0)%*%v1+c1)
L0 <- -mean(Y*log(P)+(1-Y)*log1p(-P))
L1 <- -mean(Y*log(P1)+(1-Y)*log1p(-P1))
c(old=L0,new=L1); stopifnot(L1 < L0)

# === 17 | Multilayer network: parameter count and softmax ===
# Theory 10.2. Each layer has p×k weights plus k biases. For mutually exclusive K classes, subtract max(logit) before exponentiation for numerical stability.
(8+1)*16 + (16+1)*8 + (8+1)*1
z <- c(2,1,0); ez <- exp(z-max(z)); prob <- ez/sum(ez)
print(prob); stopifnot(abs(sum(prob)-1)<1e-10)
-log(prob[2]) # true class is the second class

# === 18 | CNN and pooling by hand: one image filter ===
# Theory 10.3. A 2×2 filter is slid across a 3×3 image; each entry is the sum of the elementwise product. Max pooling returns the largest value in the region. This is the cross-correlation convention used in most CNNs.
img <- matrix(1:9,3,byrow=TRUE)
filter <- matrix(c(1,0,0,-1),2,byrow=TRUE)
feature <- matrix(c(sum(img[1:2,1:2]*filter),sum(img[1:2,2:3]*filter),
                    sum(img[2:3,1:2]*filter),sum(img[2:3,2:3]*filter)),2,byrow=TRUE)
print(img); print(feature); print(max(feature))
print(pmax(feature,0)) # ReLU detector

# === 19 | Document features and sequence order ===
# Theory 10.4–10.5. Bag-of-words discards order, embeddings map tokens to learned dense vectors, and recurrence retains state. Compare reversed inputs in a scalar recurrence.
d1 <- c("not","good"); d2 <- c("good","not")
vocab <- c("not","good")
rbind(doc1=table(factor(d1,levels=vocab)),doc2=table(factor(d2,levels=vocab)))
h1 <- tanh(.5*1+.8*0); h2 <- tanh(.5*2+.8*h1)
g1 <- tanh(.5*2+.8*0); g2 <- tanh(.5*1+.8*g1)
c(forward=h2,reversed=g2)

# === 20 | Time-series baseline and dropout arithmetic ===
# Theory 10.5.2 and 10.7. Generate an autoregressive series and fit lag-1 forecasting on the early observations only. Inverted dropout divides kept activations by keep probability during training; prediction uses the full network.
set.seed(5)
s <- as.numeric(arima.sim(list(ar=.7),n=120))
lagged <- data.frame(y=s[2:120],lag1=s[1:119])
fit_ar <- lm(y~lag1,data=lagged[1:89,])
forecast <- predict(fit_ar,newdata=lagged[90:119,])
c(model_rmse=sqrt(mean((lagged$y[90:119]-forecast)^2)),
  last_value_rmse=sqrt(mean((lagged$y[90:119]-lagged$lag1[90:119])^2)))
h <- c(2,4,6,8); mask <- c(1,0,1,0); keep <- .5
h*mask/keep

# === 21 | Pima data: inspect schema and outcome before modeling ===
# Now begin the actual comparison. The conventional CSV has nine columns, Outcome 0/1. Set headerless TRUE only if you have manually verified the same column order. The user-owned file is not included. No clinical results are precomputed.
data_file <- "diabetes.csv" # change to your local path
headerless <- FALSE # TRUE only for a verified headerless standard file
required <- c("Pregnancies","Glucose","BloodPressure","SkinThickness",
              "Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome")
stopifnot(file.exists(data_file))
raw <- read.csv(data_file, header=!headerless, check.names=FALSE)
if (headerless) { stopifnot(ncol(raw)==9); names(raw) <- required }
stopifnot(all(required %in% names(raw)))
stopifnot(all(vapply(raw[required],is.numeric,logical(1))))
stopifnot(!anyNA(raw$Outcome),all(raw$Outcome %in% c(0,1)))
stopifnot(length(unique(raw$Outcome))==2)
str(raw[required]); table(raw$Outcome)

# === 22 | Clean impossible zeros and document missingness ===
# For the conventional Pima measurements, zeros in glucose, pressure, triceps, insulin and BMI represent implausible readings; change to NA. Pregnancy count zero is valid. This is a declared data convention, not universal clinical cleaning. Do not silently delete rows.
pima <- raw |> transmute(pregnant=Pregnancies,glucose=Glucose,
                         pressure=BloodPressure,triceps=SkinThickness,
                         insulin=Insulin,mass=BMI,pedigree=DiabetesPedigreeFunction,
                         age=Age,diabetes=factor(if_else(Outcome==1,"pos","neg"),
                                                 levels=c("pos","neg"))) |>
  mutate(across(c(glucose,pressure,triceps,insulin,mass), ~na_if(.x,0)))
stopifnot(nrow(pima)==nrow(raw))
print(count(pima,diabetes)); print(colSums(is.na(pima)))
summary(pima)

# === 23 | One common split, training-only five-fold CV and recipe ===
# Every core model shares the identical partition and resamples. The recipe learns medians and normalization within each training fold; remove constant predictors before scaling. Only inspect training summaries for model choices.
set.seed(2026)
sp <- initial_split(pima,prop=.8,strata=diabetes)
train_raw <- training(sp); test_raw <- testing(sp)
folds <- vfold_cv(train_raw,v=5,strata=diabetes)
stopifnot(nrow(train_raw)+nrow(test_raw)==nrow(pima))
print(count(train_raw,diabetes)); print(folds)
rec <- recipe(diabetes~.,data=train_raw) |>
  step_indicate_na(insulin,triceps) |>
  step_impute_median(all_numeric_predictors()) |>
  step_zv(all_predictors()) |>
  step_normalize(all_numeric_predictors())
# Inspect a recipe trained on one analysis fold, not the assessment fold:
a <- analysis(folds$splits[[1]]); b <- assessment(folds$splits[[1]])
pre <- prep(rec,training=a)
print(summary(bake(pre,new_data=a)))
print(summary(bake(pre,new_data=b)))
stopifnot(!anyNA(bake(pre,new_data=a)),!anyNA(bake(pre,new_data=b)))
metrics <- metric_set(roc_auc,pr_auc)

# === 24 | Logistic regression baseline: fit on identical folds ===
# The affine score goes through a sigmoid and the coefficients minimize Bernoulli negative log-likelihood. Logistic regression is the simplest benchmark. All core tuning uses mean CV ROC AUC (PR AUC also recorded).
lr_wf <- workflow() |> add_recipe(rec) |>
  add_model(logistic_reg(mode="classification") |> set_engine("glm"))
set.seed(2026)
lr_cv <- fit_resamples(lr_wf,resamples=folds,metrics=metrics)
print(collect_metrics(lr_cv))

# === 25 | Linear SVM: tune software cost ===
# SVM with a linear kernel chooses an affine separator. cost controls margin-violation penalty. The explicit candidate grid uses actual positive cost values rather than log-scale coordinates. Recipe standardizes; set scaled=FALSE to avoid another engine-level transformation.
lin_wf <- workflow() |> add_recipe(rec) |>
  add_model(svm_linear(mode="classification",cost=tune::tune()) |>
              set_engine("kernlab",scaled=FALSE))
lin_grid <- tibble(cost=c(.05,.2,1,5,20))
set.seed(2026)
lin_cv <- tune_grid(lin_wf,resamples=folds,grid=lin_grid,metrics=metrics)
print(show_best(lin_cv,metric="roc_auc",n=5))
print(autoplot(lin_cv))

# === 26 | Polynomial and radial SVM: tune nonlinear flexibility ===
# Polynomial degree changes the richness of interactions; scale_factor controls polynomial dot-product scaling. Radial rbf_sigma is gamma in exp(−gamma distance²). Tune cost jointly with each nonlinear control.
poly_wf <- workflow() |> add_recipe(rec) |>
  add_model(svm_poly(mode="classification",cost=tune::tune(),degree=tune::tune(),scale_factor=1) |>
              set_engine("kernlab",scaled=FALSE))
poly_grid <- tidyr::crossing(cost=c(.1,1,10),degree=c(2L,3L))
set.seed(2026)
poly_cv <- tune_grid(poly_wf,resamples=folds,grid=poly_grid,metrics=metrics)
rbf_wf <- workflow() |> add_recipe(rec) |>
  add_model(svm_rbf(mode="classification",cost=tune::tune(),rbf_sigma=tune::tune()) |>
              set_engine("kernlab",scaled=FALSE))
rbf_grid <- tidyr::crossing(cost=c(.1,1,10),rbf_sigma=c(.005,.03,.2))
set.seed(2026)
rbf_cv <- tune_grid(rbf_wf,resamples=folds,grid=rbf_grid,metrics=metrics)
print(show_best(poly_cv,metric="roc_auc",n=6))
print(show_best(rbf_cv,metric="roc_auc",n=9))
print(autoplot(rbf_cv))

# === 27 | One-hidden-layer neural network: tune units and decay ===
# nnet fits a sigmoid-hidden-layer MLP using BFGS. Its maxit is mapped from epochs, unlike mini-batch epochs. hidden_units controls representational capacity; penalty maps to weight decay. Compare on the same resamples.
mlp_wf <- workflow() |> add_recipe(rec) |>
  add_model(mlp(mode="classification",hidden_units=tune::tune(),penalty=tune::tune(),epochs=350) |>
              set_engine("nnet",MaxNWts=5000,trace=FALSE))
mlp_grid <- tidyr::crossing(hidden_units=c(2L,4L,8L,12L),
                            penalty=c(.0001,.001,.01,.1))
set.seed(2026)
mlp_cv <- tune_grid(mlp_wf,resamples=folds,grid=mlp_grid,metrics=metrics)
print(show_best(mlp_cv,metric="roc_auc",n=8))
print(autoplot(mlp_cv))

# === 28 | Select and refit using training CV only ===
# Choose each model family’s hyperparameters via training CV. Do not inspect held-out performance until these decisions are fixed. Report selected settings and resampling performance; the selected CV scores themselves are optimistic for model selection.
print(collect_metrics(lr_cv)); print(show_best(lin_cv,metric="roc_auc",n=1))
print(show_best(poly_cv,metric="roc_auc",n=1)); print(show_best(rbf_cv,metric="roc_auc",n=1))
print(show_best(mlp_cv,metric="roc_auc",n=1))
lin_best <- select_best(lin_cv,metric="roc_auc")
poly_best <- select_best(poly_cv,metric="roc_auc")
rbf_best <- select_best(rbf_cv,metric="roc_auc")
mlp_best <- select_best(mlp_cv,metric="roc_auc")
set.seed(2026)
final_lr <- fit(lr_wf,data=train_raw)
final_lin <- fit(finalize_workflow(lin_wf,lin_best),data=train_raw)
final_poly <- fit(finalize_workflow(poly_wf,poly_best),data=train_raw)
final_rbf <- fit(finalize_workflow(rbf_wf,rbf_best),data=train_raw)
final_mlp <- fit(finalize_workflow(mlp_wf,mlp_best),data=train_raw)
print(extract_fit_engine(final_mlp)$convergence)

# === 29 | Inspect support vectors, network weights and parameters ===
# The fitted SVM boundary depends on support vectors. The MLP stores learned weights, not causal coefficients. Count actual prepared features after recipe transformations.
c(linear=kernlab::nSV(extract_fit_engine(final_lin)),
  poly=kernlab::nSV(extract_fit_engine(final_poly)),
  rbf=kernlab::nSV(extract_fit_engine(final_rbf)))
pre_final <- prep(rec,training=train_raw)
pp <- bake(pre_final,new_data=train_raw)
p <- ncol(pp)-1; k <- mlp_best$hidden_units
c(features=p,hidden=k,expected_weights=(p+1)*k+(k+1))
print(length(extract_fit_engine(final_mlp)$wts))

# === 30 | One held-out test evaluation: prediction probabilities ===
# All five models now produce event probabilities. Kernlab uses a separate Platt-style probability mapping, which may not be well calibrated. Using the same test rows allows paired model comparisons. The default probability columns should match the positive first factor level.
pred <- tibble(row_id=seq_len(nrow(test_raw)),diabetes=test_raw$diabetes,
               Logistic=predict(final_lr,test_raw,type="prob")$.pred_pos,
               Linear_SVM=predict(final_lin,test_raw,type="prob")$.pred_pos,
               Polynomial_SVM=predict(final_poly,test_raw,type="prob")$.pred_pos,
               RBF_SVM=predict(final_rbf,test_raw,type="prob")$.pred_pos,
               MLP=predict(final_mlp,test_raw,type="prob")$.pred_pos) |>
  pivot_longer(-c(row_id,diabetes),names_to="model",values_to="prob")
stopifnot(nrow(pred)==5*nrow(test_raw),all(is.finite(pred$prob)),
          all(pred$prob>=0 & pred$prob<=1))

# === 31 | Evaluate and visualize ROC, PR, Brier and log loss ===
# AUC evaluates ranking, PR AUC reflects precision versus recall and depends on event prevalence, Brier averages squared probability error, BCE/log loss penalizes confident mistakes. Current yardstick uses a single event probability for binary data. Compute Brier and BCE directly for transparency.
results <- pred |> group_by(model) |>
  summarise(auc=roc_auc_vec(diabetes,prob,event_level="first"),
            pr_auc=pr_auc_vec(diabetes,prob,event_level="first"),
            brier=mean((as.numeric(diabetes=="pos")-prob)^2),
            log_loss=mean(-log(pmax(1e-15,if_else(diabetes=="pos",prob,1-prob)))),
            .groups="drop")
print(results); print(mean(test_raw$diabetes=="pos"))
print(pred |> group_by(model) |> roc_curve(diabetes,prob,event_level="first") |>
        autoplot())
print(pred |> group_by(model) |> pr_curve(diabetes,prob,event_level="first") |>
        autoplot())

# === 32 | Calibration, classification threshold and uncertainty ===
# Group predicted probabilities into five roughly equal-sized groups per model. Compare mean predicted to observed rate; a small test set makes bins noisy. A fixed .5 threshold is illustrative, not clinically optimized. A paired AUC difference needs paired uncertainty; this lab does not perform formal superiority tests.
cal <- pred |> group_by(model) |> mutate(bin=ntile(prob,5)) |>
  group_by(model,bin) |> summarise(n=n(),predicted=mean(prob),
                                 observed=mean(diabetes=="pos"),.groups="drop")
print(cal)
print(ggplot(cal,aes(predicted,observed,color=model))+geom_point()+geom_line()+
        geom_abline(slope=1,intercept=0,linetype=2)+coord_equal(xlim=c(0,1),ylim=c(0,1))+
        labs(x="Mean predicted probability",y="Observed event fraction"))
cm_dat <- pred |> mutate(estimate=factor(if_else(prob>=.5,"pos","neg"),
                                         levels=c("pos","neg")))
print(cm_dat |> group_by(model) |> conf_mat(diabetes,estimate))
print(cm_dat |> group_by(model) |> sens(diabetes,estimate,event_level="first"))
print(cm_dat |> group_by(model) |> spec(diabetes,estimate,event_level="first"))

# === 33 | Record your research result, not a fabricated one ===
# Save the metric table and session metadata to your working directory. Compare models with the original protocol and document limitations. For a prospective clinical prediction project, use pre-index features, grouped patients and external validation.
write.csv(results,"islr9_10_holdout_metrics.csv",row.names=FALSE)
writeLines(capture.output(sessionInfo()),"islr9_10_sessionInfo.txt")
print(results)
