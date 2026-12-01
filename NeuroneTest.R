######### activation function ##########
sigmoid <- function(Z) {
  A <- 1/(1 + exp(-Z))
  cache <- Z
  return(list(A = A, Z = Z))
}
relu <- function(Z) {
  A <- pmax(Z, 0)
  cache <- Z
  return(list(A = A, Z = Z))
}
tanh <- function(Z) {
  A <- sinh(Z)/cosh(Z)
  cache <- Z
  return(list(A = A, Z = Z))
}
softmax <- function(Z) {
  # get unnormalized probabilities
  exp_scores = exp(t(Z))
  # get the normalized probabilities
  A = exp_scores/rowSums(exp_scores)
  return(list(A = A, Z = Z))
}
identity = function(Z){
  return(list(A = Z , Z = Z))
}


##########derivative of activation function##########
#  dZ: derivative of loss wrt to Z
# DA*f'(Z)  with f' the derivative
derivative_sigmoid <- function(dA, cache) {
  Z <- cache
  s <- 1/(1 + exp(-Z))
  dZ <- dA * s * (1 - s)
  return(dZ)
}
derivative_relu <- function(dA, cache) {
  Z <- cache
  dZ <- dA
  a <- (Z > 0) # Find which values of Z are greater than zero
  dZ <- dZ * a # when Z <= 0, dZ is set to zero
  return(dZ)
}
derivative_tanh <- function(dA, cache) {
  Z = cache
  a = sinh(Z)/cosh(Z)
  dZ = dA * (1 - a^2)
  return(dZ)
}

R_ = function(reward , t , gamma = .9){  #sicounted rewad starting from t
  #browser()
  total = 0
  for(tau in t:length(reward ) ){
    total  = total + (gamma^(tau - t))*reward[tau]
  }
  return(total)
}
get_discounted_R = function(reward , gamma = .9){
  return(sapply(1:length(reward), function(t){return(R_(reward , t , gamma) )}))
}

entropy = function( prob ){
  return(-sum(prob*log(prob)))
}


derivative_softmax <- function(dA, cache, X , Y , num_classes ){
  #browser()
  # Y: l'action
  # cache: Z
  #X ataovy rewards
  #sty mapiasa lil ay DAL aza izy eto , X
  # num_classes = action 
  y.mat <- matrix(Y, ncol = 1)
  n = length(num_classes)
  y <- matrix(0, nrow = length(Y), ncol = n)
  for (i in 1:n ) {
    y[y.mat[, 1] == num_classes[i] , i] <- 1
  }
  
  Z <- cache
  exp_scores = exp(t(Z))
  probs = exp_scores/rowSums(exp_scores)
  dZ = probs - y  #Already modified
  reward = get_discounted_R(X , gamma = .9)
  reward = (reward - mean(reward))/sd(reward)
  dZ = dZ*reward
  #probs* 
  return(dZ)  #dZ doit etre transposer après
}
derivative_identity = function(dA , cache){
  Z = cache
  dZ = dA
  return(dZ)
}
##################neural net function###############################

initialize_params <- function(layers_dims, initialization){
  #set.seed(2)
  # make the parameter in a list
  layerParams <- list()
  ############ for each layer in the neural networks################
  for(layer in 2:length(layers_dims)){
    if(initialization == 'zero'){
      n = 0 * rnorm(layers_dims[layer] * layers_dims[layer - 1])
      layerParams[[paste('W', layer - 1, sep = "")]] =
        matrix(n,
               nrow = layers_dims[layer],
               ncol = layers_dims[layer - 1])
      layerParams[[paste('b', layer - 1, sep = "")]] =
        matrix(rep(0, layers_dims[layer]),
               nrow = layers_dims[layer],
               ncol = 1)
    }
    else if(initialization == 'random'){
      n = rnorm(layers_dims[layer] * layers_dims[layer - 1],
                mean = 0,
                sd = 1) * 0.01
      layerParams[[paste('W', layer - 1, sep = "")]] =
        matrix(n,
               nrow = layers_dims[layer],
               ncol = layers_dims[layer - 1])
      layerParams[[paste('b', layer - 1, sep = "")]] =
        matrix(rep(0, layers_dims[layer]),
               nrow = layers_dims[layer],
               ncol = 1)
    }
    else if(initialization == 'He'){
      n = rnorm(layers_dims[layer] * layers_dims[layer - 1], mean = 0, sd = 1) *
        sqrt(2/layers_dims[layer - 1])
      layerParams[[paste('W',layer - 1, sep = "")]] =
        matrix(n,
               nrow = layers_dims[layer],
               ncol = layers_dims[layer - 1])
      layerParams[[paste('b',layer - 1,sep = "")]] =
        matrix(rep(0, layers_dims[layer]),
               nrow = layers_dims[layer],
               ncol = 1)
    }
    else if(initialization == 'Xavier'){
      n = rnorm(layers_dims[layer] * layers_dims[layer - 1], mean = 0, sd = 1) *
        sqrt(1 / layers_dims[layer - 1])
      layerParams[[paste('W',layer - 1, sep = "")]] =
        matrix(n,
               nrow = layers_dims[layer],
               ncol = layers_dims[layer - 1])
      layerParams[[paste('b',layer - 1, sep = "")]] =
        matrix(rep(0, layers_dims[layer]),
               nrow = layers_dims[layer],
               ncol = 1)
    }
  }
  return(layerParams)
}
f_prop_helper <- function(A_prev, W, b, hidden_layer_act){
  Z <-sweep(W %*% A_prev, 1, b, '+')
  #store the parameter and activation valeur in the operations
  forward_cache <- list("A_prev" = A_prev, "W" = W, "b" = b)
  if(hidden_layer_act == "sigmoid"){
    act_values = sigmoid(Z)
  }
  else if (hidden_layer_act == "relu"){
    act_values = relu(Z)
  }
  else if(hidden_layer_act == 'tanh'){
    act_values = tanh(Z)
  }
  else if(hidden_layer_act == 'softmax'){
    act_values = softmax(Z)
  }
  else if(hidden_layer_act == 'linear'){
    act_values = identity(Z)
  }
  cache <- list("forward_cache" = forward_cache,
                "activation_cache" = act_values[['Z']])
  return(list("A" = act_values[['A']], "cache" = cache))
}  ## ILAINA
forward_prop <- function(X, parameters, hidden_layer_act, output_layer_act) {
  ################initialisation###################
   caches <- list()
  A <- X
  L <- length(parameters)/2
  ########for each layer in the neural netwrk################
  for (l in 1:(L - 1)) {
    A_prev <- A
    W <- parameters[[paste("W", l, sep = "")]]
    b <- parameters[[paste("b", l, sep = "")]]
    actForward <- f_prop_helper(A_prev, W, b, hidden_layer_act[[l]])
    A <- actForward[["A"]]
    caches[[l]] <- actForward
  }
  ###################for the last layer####################
  W <- parameters[[paste("W", L, sep = "")]]
  b <- parameters[[paste("b", L, sep = "")]]
  actForward = f_prop_helper(A, W, b, output_layer_act)
  AL <- actForward[["A"]]
  caches[[L]] <- actForward
  #################return an list##############
  return(list(AL = AL, caches = caches))
}
compute_cost <- function(AL, X, Y, num_classes, output_layer_act){
  if(output_layer_act == "sigmoid"){
    m = length(Y)
    cross_entropy_cost = -(sum(Y * log(AL) + (1 - Y) * log(1 - AL))) / m
  }
  else if(output_layer_act == "softmax"){
    m = ncol(X)
    y.mat <- matrix(Y, ncol = 1)
    y <- matrix(0, nrow = m, ncol = num_classes)
    for (i in 0:(num_classes - 1)) {
      y[y.mat[, 1] == i, i+1] <- 1
    }
    correct_logprobs <- -log(AL)
    cross_entropy_cost <- sum(correct_logprobs * y) / m
  }
  else if(output_layer_act == "linear"){
    m = ncol(Y)
    cross_entropy_cost = sum((AL - Y)^2)/m
  }
  return(cross_entropy_cost)
}
back_prop_helper <- function(dA, cache, Y, hidden_layer_act, num_classes){
  #########obtaining the W , b , Z , A from cache##################
  forward_cache <-cache[['forward_cache']]
  # Get Z
  activation_cache <- cache[['activation_cache']]
  A_prev <- forward_cache[['A_prev']]
  m = dim(A_prev)[2]
  ########## get the dZ#############################
  if(hidden_layer_act == "relu"){
    dZ <- derivative_relu(dA, activation_cache)
  }
  else if(hidden_layer_act == "sigmoid"){
    dZ <- derivative_sigmoid(dA, activation_cache)
  }
  else if(hidden_layer_act == "tanh"){
    dZ <- derivative_tanh(dA, activation_cache)
  }
  else if(hidden_layer_act == "softmax"){
    dZ <- derivative_softmax(dAL, activation_cache, X, Y, num_classes)
  }
  else if(hidden_layer_act == "linear"){
    dZ <- derivative_identity(dA , activation_cache)
  }
  ##########backpropagation part#####################
  W <- forward_cache[['W']]
  b <- forward_cache[['b']]
  m = dim(A_prev)[2]
  if(hidden_layer_act == 'softmax'){
    dW = 1 / m * t(dZ) %*% t(A_prev) #+ (lambd / m) * W
    db = 1 / m * colSums(dZ)
    dA_prev = t(W) %*% t(dZ)
  }
  else{
    dW = 1 / m * dZ %*% t(A_prev)
    db = 1 / m * rowSums(dZ)
    dA_prev = t(W) %*% dZ
  }
  #########return a list###################
  return(list("dA_prev" = dA_prev, "dW" = dW, "db" = db))
}
back_prop <- function(AL,
                      Y,
                      caches,
                      hidden_layer_act,
                      output_layer_act,
                      num_classes){
  ########initilization###########################
  gradients = list()
  L = length(caches)
  m = dim(AL)[2]
  ##########get dAL for the last layer######################
  if(output_layer_act == "sigmoid"){
    dAL = -((Y/AL) - (1 - Y)/(1 - AL))
  }
  else if(output_layer_act == 'softmax') {
    y.mat <- matrix(Y, ncol = 1)
    y <- matrix(0, nrow = length(Y), ncol = num_classes)
    for (i in 0:(num_classes - 1)) {
      y[y.mat[, 1] == i, i + 1] <- 1
    }
    dAL = (AL - y)
  }
  else if(output_layer_act == 'linear'){
    dAL = 2*(AL - Y) 
  }
  ###########gradients of the last layer###################
  current_cache = caches[[L]]$cache
  loop_back_vals <- back_prop_helper(dAL, current_cache,
                                     Y,
                                     hidden_layer_act = output_layer_act,
                                     num_classes)
  gradients[[paste("dA", L, sep = "")]] <- loop_back_vals[['dA_prev']]
  gradients[[paste("dW", L, sep = "")]] <- loop_back_vals[['dW']]
  gradients[[paste("db", L, sep = "")]] <- loop_back_vals[['db']]
  ##############get the gradient of the other layer######################
  for(l in (L - 1):1){
    current_cache = caches[[l]]$cache
    loop_back_vals = back_prop_helper(gradients[[paste('dA', l + 1, sep = "")]],
                                      current_cache,
                                      Y,
                                      hidden_layer_act[[l]],
                                      num_classes)
    gradients[[paste("dA", l, sep = "")]] <- loop_back_vals[['dA_prev']]
    gradients[[paste("dW", l, sep = "")]] <- loop_back_vals[['dW']]
    gradients[[paste("db", l, sep = "")]] <- loop_back_vals[['db']]
  }
  ##############return the list of the gradients#########################
  return(gradients)
}
######### neural net function fi regularization ######################################
forward_prop_Reg <- function(X,
                             parameters,
                             hidden_layer_act,
                             output_layer_act,
                             keep_prob){
  ##########Initialization#####################
  dropout_matrix <- list()  #list to tore the dropout matrix(boolean)
  caches <- list()  # caches to store the values
  A <- X  # the input
  L <- length(parameters) / 2 # then umber of layer (input layer note included)
  ##########forward loop for all layer except the last#############
  for(l in 1:(L - 1)){ #for each layer
    
    A_prev <- A  # the input (previous acitvation)
    W <- parameters[[paste("W", l, sep = "")]]
    b <- parameters[[paste("b", l, sep = "")]]
    ##############forward step######################
    actForward <- f_prop_helper(A_prev, W, b, hidden_layer_act[[l]])
    A <- actForward[['A']]  # the activation value
    caches[[l]] <-actForward  # store the current cache to global cache
    # Randomly drop some activation units
    ################ Create a matrix with the same shape as A ##########
    #set.seed(1)
    i = dim(A)[1]
    j = dim(A)[2]
    k <- rnorm(i * j)
    # Convert values in k to between 0 and 1
    k = (k - min(k)) / (max(k) - min(k))
    # Create a matrix of D
    D <- matrix(k, nrow = i, ncol = j)
    # Find D which is less than equal to keep_prob
    D <- D <= keep_prob
    # Shut down those neurons which are less than keep_prob
    A <- A * D
    # Scale the value of neurons that have not been
    # shut down to keep the expected values
    A <- A / keep_prob
    dropout_matrix[[paste("D", l, sep = "")]] <- D
  }
  ############# For the last layer #################
  W <- parameters[[paste("W", L, sep = "")]]
  b <- parameters[[paste("b", L, sep = "")]]
  actForward = f_prop_helper(A, W, b, output_layer_act)
  #sao dia ato nohon'ny linear
  AL <- actForward[['A']]
  caches[[L]] <- actForward
  ###########return list################################
  # but the activation is dropped for some neurons
  #keep that in mind
  return(list("AL" = AL, "caches" = caches, "dropout_matrix" = dropout_matrix))
}
back_prop_Reg_helper = function(dA , cache , X , Y , num_classes , 
                                hidden_layer_act , lambd){
  
  # BACKPROPAGATION FOR ONE LAYER
  # DA is the Dloss/DA the next layer?
  ############GET THE CACHE FRO FORWARD N LAYER#############
  forward_cache = cache[['forward_cache']]# cahce from the f_prop_helper functon
  # W , b , A_prev
  activation_cache = cache[['activation_cache']] # the Z value
  A_prev = forward_cache[['A_prev']]  # the A_prev before the layer
  m = dim(A_prev)[2] # the number of observations
  
  ############CALCULATE THE DLoss/dZ#########################
  if(hidden_layer_act == "relu"){
    dZ <- derivative_relu(dA, activation_cache)
  }
  else if(hidden_layer_act == "sigmoid"){
    dZ <- derivative_sigmoid(dA, activation_cache)
  }
  else if(hidden_layer_act == "tanh"){
    dZ <- derivative_tanh(dA, activation_cache)
  }
  else if(hidden_layer_act == "softmax"){
    dZ <- derivative_softmax(dAL, activation_cache, X, Y, num_classes)
  }
  else if(hidden_layer_act == "linear"){
    dZ <- derivative_identity(dA , activation_cache)
    #misy_blem @ dA
  }
  ############BACKPROPAGATION for the layer##########################
  #get the parameters
  W  = forward_cache[["W"]]
  b = forward_cache[["b"]]
  if(hidden_layer_act == 'softmax'){
    dW = t(dZ) %*% t(A_prev) +  (lambd)*W
    db = colSums(dZ) + (lambd)*b
    dA_prev = t(W) %*% t(dZ)
  }
  else{
    dW = 1/m*dZ %*% t(A_prev) + (lambd/m) * W    #1 / m * dZ %*% t(A_prev) + (lambd / m) * W  REHEFA MEAN SQAURE LOSS
    db =1/m* rowSums(dZ) + (lambd/m)*b  #1 / m * rowSums(dZ) + (lambd/m)*b  # CUSTOMIZATION
    dA_prev = t(W) %*% dZ
  }  # get the gradients of the parameters
  ################return a list###############################
  # note dA_prev is used to get the gradients of the previous layer
  return(list("dA_prev" = dA_prev , "dW" = dW , "db" = db))
}
back_prop_Reg = function(AL , X , Y , 
                         num_classes , caches , hidden_layer_act , 
                         output_layer_act , keep_prob , 
                         dropout_matrix , 
                         lambd){
  #browser()
  ##############INITIALIZATION#####################
  gradients = list()
  L = length(caches)  # the number of layer caches is a list of all caches for
  #each layer during propagation step
  dim = dim(AL)[2]  # thenumber of observations
  #AL is the output: matrix (ncol = nb observation , nrow = output dimension)
  ############get the first DA ###############################
  #  DA is a matrix the sae dimension as AL
  if(output_layer_act == "sigmoid"){
    dAL = -((Y/AL) - (1 - Y)/(1 - AL))
  }
  else if(output_layer_act == 'softmax') {
    y.mat <- matrix(Y, ncol = 1)
    n = length(num_classes)
    y <- matrix(0, nrow = length(Y), ncol = n)
    for (i in 1:n ) {
      y[y.mat[, 1] == num_classes[i] ,i] <- 1
    }
    dAL = (AL - y)
  }
  else{
    dAL = 2*(AL - Y)
  }
  ################backpropagation for the last layer##################
  # for the hyperparameter
  ######### get the  gradients
  current_cache = caches[[L]]$cache
  if(lambd == 0){  # laambd the hyper_parameter for the regularization
    loop_back_reg_vals <- back_prop_Reg_helper(dAL,
                                               current_cache,
                                               X, Y,
                                               num_classes,
                                               hidden_layer_act =
                                                 output_layer_act,
                                               lambd)
  } 
  else{
    loop_back_reg_vals = back_prop_Reg_helper(dAL, current_cache,
                                              X, Y,
                                              num_classes,
                                              hidden_layer_act =
                                                output_layer_act,
                                              lambd)
  }
  ######### assigned it
  if(output_layer_act == "sigmoid"){
    gradients[[paste("dA", L, sep = "")]] <- loop_back_reg_vals[['dA_prev']]
    #dA is used for the previous layer to compute 
    #their gradients
  }
  else if(output_layer_act == "softmax"){
    gradients[[paste("dA", L, sep = "")]] <- (loop_back_reg_vals[['dA_prev']])
    #dA is used for the previous layer to compute 
    #their gradients
  }
  else if(output_layer_act == "linear"){
    gradients[[paste("dA", L, sep = "")]] <- loop_back_reg_vals[['dA_prev']]
  }
  gradients[[paste("dW", L, sep = "")]] <- loop_back_reg_vals[['dW']]
  gradients[[paste("db", L, sep = "")]] <- loop_back_reg_vals[['db']]
  # loop_back_reg_values is similar to  back_prop_reg_helper
  # keep it in mind
  ############ back_propagation all previous layer#######################
  for(l in (L-1):1){
    #get the cache from the forward caches 
    current_cache = caches[[l]]$cache
    #compute the gradients with respect to condition
    if (lambd == 0 & keep_prob < 1){
      D <- dropout_matrix[[paste("D", l, sep = "")]]
      # Multiply gradient with dropout matrix &
      # divide by keep_prob to keep expected value same
      gradients[[paste('dA', l + 1, sep = "")]] =
        gradients[[paste('dA', l + 1, sep = "")]] * D / keep_prob
      loop_back_vals <- back_prop_Reg_helper(gradients[[paste('dA',
                                                              l + 1,
                                                              sep = "")]],
                                             current_cache,
                                             X,
                                             Y,
                                             num_classes,
                                             hidden_layer_act[[l]],
                                             lambd)
    }
    else if( lambd != 0 & keep_prob == 1 ){
      loop_back_vals = back_prop_Reg_helper(gradients[[paste('dA',
                                                             l + 1,
                                                             sep = "")]],
                                            current_cache,
                                            X,
                                            Y,
                                            num_classes,
                                            hidden_layer_act[[l]],
                                            lambd)
    }
    else if(lambd == 0 & keep_prob == 1){
      loop_back_vals = back_prop_Reg_helper(gradients[[paste('dA',
                                                             l + 1,
                                                             sep = "")]],
                                            current_cache,
                                            X,
                                            Y,
                                            num_classes,
                                            hidden_layer_act[[l]],
                                            lambd = 0)
    }
    # assigned it to the gradients list
    gradients[[paste("dA", l, sep = "")]] <- loop_back_vals[['dA_prev']]
    gradients[[paste("dW", l, sep = "")]] <- loop_back_vals[['dW']]
    gradients[[paste("db", l, sep = "")]] <- loop_back_vals[['db']]
  }
  ##########return list of gradients#################
  return(gradients)
}


compute_cost = function(AL , Y){
  m = dim(AL)[2] #nombre d'observations
  return(sum((AL - Y)^2)/m)
}
############update params with function of optimizer

update_params <- function(parameters, gradients, learning_rate) {  
  #SI GRADIENT DESCENT NEGATIFS
  # GRADIENT ASCENT POSITIFS
  L = length(parameters)/2
  for (l in 1:L) {
    parameters[[paste("W", l, sep = "")]] = parameters[[paste("W",
                                                              l, sep = "")]] - learning_rate * gradients[[paste("dW",
                                                                                                                l, sep = "")]]
    parameters[[paste("b", l, sep = "")]] = parameters[[paste("b",
                                                              l, sep = "")]] - learning_rate * gradients[[paste("db",
                                                                                                                l, sep = "")]]
  }
  return(parameters)
}


#intitialize the velocity to zero
initialize_velocity <- function(parameters) {
  L = length(parameters)/2
  v = list()
  for (layer in 1:L) {
    v[[paste("dW", layer, sep = "")]] = 0 * parameters[[paste("W",
                                                              layer, sep = "")]]
    v[[paste("db", layer, sep = "")]] = 0 * parameters[[paste("b",
                                                              layer, sep = "")]]
  }
  return(v)
}

update_params_with_momentum <- function(parameters, gradients,
                                        velocity, beta, 
                                        learning_rate) {
  L = length(parameters)/2
  for (l in 1:L) {
    velocity[[paste("dW", l, sep = "")]] = beta * velocity[[paste("dW",
                                                                  l, sep = "")]] + (1 - beta) * gradients[[paste("dW",
                                                                                                                 l, sep = "")]]
    velocity[[paste("db", l, sep = "")]] = beta * velocity[[paste("db",
                                                                  l, sep = "")]] + (1 - beta) * gradients[[paste("db",
                                                                                                                 l, sep = "")]]
    parameters[[paste("W", l, sep = "")]] = parameters[[paste("W",
                                                              l, sep = "")]] - learning_rate * velocity[[paste("dW",
                                                                                                               l, sep = "")]]
    parameters[[paste("b", l, sep = "")]] = parameters[[paste("b",
                                                              l, sep = "")]] - learning_rate * velocity[[paste("db",
                                                                                                               l, sep = "")]]
  }
  return(list(parameters = parameters, Velocity = velocity))
}

# Adam optimizer initialize
initialize_adam <- function(parameters) {
  L = length(parameters)/2
  v = list()
  s = list()
  for (layer in 1:L) {
    v[[paste("dW", layer, sep = "")]] = 0 * parameters[[paste("W",
                                                              layer, sep = "")]]
    v[[paste("db", layer, sep = "")]] = 0 * parameters[[paste("b",
                                                              layer, sep = "")]]
    s[[paste("dW", layer, sep = "")]] = 0 * parameters[[paste("W",
                                                              layer, sep = "")]]
    s[[paste("db", layer, sep = "")]] = 0 * parameters[[paste("b",
                                                              layer, sep = "")]]
  }
  return(list(V = v, S = s))
}


update_params_with_adam <- function(parameters, gradients, v,
                                    s, t, beta1, beta2, 
                                    learning_rate, epsilon) {
  L = length(parameters)/2
  v_corrected = list()
  s_corrected = list()
  for (layer in 1:L) {
    v[[paste("dW", layer, sep = "")]] = beta1 * v[[paste("dW",
                                                         layer, sep = "")]] + (1 - beta1) * (gradients[[paste("dW",
                                                                                                              layer, sep = "")]])
    v[[paste("db", layer, sep = "")]] = beta1 * v[[paste("db",
                                                         layer, sep = "")]] + (1 - beta1) * gradients[[paste("db",
                                                                                                             layer, sep = "")]]
    v_corrected[[paste("dW", layer, sep = "")]] = v[[paste("dW",
                                                           layer, sep = "")]]/(1 - beta1^t)
    v_corrected[[paste("db", layer, sep = "")]] = v[[paste("db",
                                                           layer, sep = "")]]/(1 - beta1^t)
    s[[paste("dW", layer, sep = "")]] = beta2 * s[[paste("dW",
                                                         layer, sep = "")]] + (1 - beta2) * (gradients[[paste("dW",
                                                                                                              layer, sep = "")]])^2
    s[[paste("db", layer, sep = "")]] = beta2 * s[[paste("db",
                                                         layer, sep = "")]] + (1 - beta2) * (gradients[[paste("db",
                                                                                                              layer, sep = "")]])^2
    s_corrected[[paste("dW", layer, sep = "")]] = s[[paste("dW",
                                                           layer, sep = "")]]/(1 - beta2^t)
    s_corrected[[paste("db", layer, sep = "")]] = s[[paste("db",
                                                           layer, sep = "")]]/(1 - beta2^t)
    parameters[[paste("W", layer, sep = "")]] = parameters[[paste("W",
                                                                  layer, sep = "")]] - learning_rate * (v_corrected[[paste("dW",
                                                                                                                           layer, sep = "")]])/(sqrt(s_corrected[[paste("dW",
                                                                                                                                                                        layer, sep = "")]]) + epsilon)
    parameters[[paste("b", layer, sep = "")]] = parameters[[paste("b",
                                                                  layer, sep = "")]] - learning_rate * (v_corrected[[paste("db",
                                                                                                                           layer, sep = "")]])/(sqrt(s_corrected[[paste("db",
                                                                                                                                                                        layer, sep = "")]]) + epsilon)
  }
  return(list(parameters = parameters, Velocity = v, S = s))
}







###########################GRAPH TO USE##########################################
require(ggplot2)
N <- 400 # number of points per class
D <- 2 # dimensionality
K <- 2 # number of classes
X <- data.frame() # data matrix (each row = single example)
Y <- data.frame() # class labels
set.seed(308)
for (j in (1:2)) {
  r <- seq(0.05, 1, length.out = N) # radius
  t <- seq((j - 1) * 4.7, j * 4.7, length.out = N) + rnorm(N,
                                                           sd = 0.3) # theta
  Xtemp <- data.frame(x = r * sin(t), y = r * cos(t))
  ytemp <- data.frame(matrix(j, N, 1))
  X <- rbind(scale(X), Xtemp)
  Y <- rbind(Y, ytemp)
}
data <- cbind(X, Y)
colnames(data) <- c(colnames(X), "label")
x_min <- min(X[, 1]) - 0.2
x_max <- max(X[, 1]) + 0.2
y_min <- min(X[, 2]) - 0.2
y_max <- max(X[, 2]) + 0.2
ggplot(data) + geom_point(aes(x = x,
                              y = y,
                              color = as.character(label)),
                          size = 1) +
  theme_bw(base_size = 15) +
  xlim(x_min, x_max) +
  ylim(y_min, y_max) +
  coord_fixed(ratio = 0.8) +
  theme(axis.ticks=element_blank(),
        panel.grid.major = element_blank(),
        panel.grid.minor = element_blank(),
        axis.text=element_blank(),
        axis.title=element_blank(),
        legend.position = 'none')





















































######################## 3 TYPES OF BACTCH#############################################

random_mini_batches <- function(X, Y, mini_batch_size, seed){
  set.seed(seed)
  # Get number of training samples
  m = dim(X)[2]
  # Initialize mini batches
  mini_batches = list()
  # Create a list of random numbers
  rand_sample = c(sample(m))
  # Randomly shuffle the training data
  shuffled_X = X[, rand_sample]
  shuffled_Y = Y[rand_sample]
  # Compute number of mini batches
  num_minibatches = floor(m / mini_batch_size)
  batch = 0
  for(i in 0:(num_minibatches - 1)){
    batch = batch + 1
    # Set the lower & upper bound of the mini batches
    lower = (i * mini_batch_size) + 1
    upper = ((i + 1) * mini_batch_size)
    mini_batch_X = shuffled_X[, lower:upper]
    mini_batch_Y = shuffled_Y[lower:upper]
    mini_batch = list("mini_batch_X" = mini_batch_X,
                      "mini_batch_Y" = mini_batch_Y)
    mini_batches[[batch]] = mini_batch
  }
  # If the batch size does not divide evenly with mini batch size
  if(m %% mini_batch_size != 0){
    # Set the start and end of last batch
    start = floor(m / mini_batch_size) * mini_batch_size
    end = start + m %% mini_batch_size
    mini_batch_X = shuffled_X[, (start + 1):end]
    mini_batch_Y = shuffled_Y[(start + 1):end]
    mini_batch_last = list("mini_batch_X" = mini_batch_X,
                           "mini_batch_Y" = mini_batch_Y)
    mini_batches[[batch + 1]] <- c(mini_batch, mini_batch_last)
  }
  return(mini_batches)
}

#############################OTHER TEST#################################

# velocity optimizer
predict_model <- function(parameters, X, hidden_layer_act, output_layer_act){
  pred <- numeric()
  scores <- forward_prop(X,
                         parameters,
                         hidden_layer_act,
                         output_layer_act)[['AL']]
  if(output_layer_act == 'softmax') {
    pred <- apply(scores, 1, which.max)
  }
  else{
    for(i in 1:ncol(scores)){
      if(scores[i] > 0.5) pred[i] = 1
      else pred[i] = 0
    }
  }
  return (pred)
}

n_layer_model <- function(X,
                          Y,
                          X_test,
                          Y_test,
                          layers_dims,
                          hidden_layer_act,
                          output_layer_act,
                          learning_rate,
                          num_iter,
                          initialization,
                          print_cost = F){
  set.seed(1)
  costs <- NULL
  parameters <- initialize_params(layers_dims, initialization)
  num_classes <- length(unique(Y))
  start_time <- Sys.time()
  for( i in 0:num_iter){
    AL = forward_prop(X,
                      parameters,
                      hidden_layer_act,
                      output_layer_act)[['AL']]
    caches = forward_prop(X,
                          parameters,
                          hidden_layer_act,
                          output_layer_act)[['caches']]
    cost <- compute_cost(AL,
                         X,
                         Y,
                         num_classes,
                         output_layer_act)
    gradients = back_prop(AL,
                          Y,
                          caches,
                          hidden_layer_act,
                          output_layer_act,
                          num_classes)
    parameters = update_params(parameters,
                               gradients,
                               learning_rate)
    costs <- c(costs, cost)
    if(print_cost == T & i %% 1000 == 0){
      cat(sprintf("Cost after iteration %d = %05f\n", i, cost))
    }
  }
  if(output_layer_act != 'softmax'){
    pred_train <- predict_model(parameters,
                                X,
                                hidden_layer_act,
                                output_layer_act)
    Tr_acc <- mean(pred_train == Y) * 100
    pred_test <- predict_model(parameters,
                               X_test,
                               hidden_layer_act,
                               output_layer_act)
    Ts_acc <- mean(pred_test == Y_test) * 100
    cat(sprintf("Cost after iteration %d, = %05f;
Train Acc: %#.3f, Test Acc: %#.3f, \n",
                i, cost, Tr_acc, Ts_acc))
  }
  else if(output_layer_act == 'softmax'){
    pred_train <- predict_model(parameters,
                                X,
                                hidden_layer_act,
                                output_layer_act)
    Tr_acc <- mean((pred_train - 1) == Y)
    pred_test <- predict_model(parameters,
                               X_test,
                               hidden_layer_act,
                               output_layer_act)
    Ts_acc <- mean((pred_test - 1) == Y_test)
    cat(sprintf("Cost after iteration , %d, = %05f;
Train Acc: %#.3f, Test Acc: %#.3f, \n",
                i, cost, Tr_acc, Ts_acc))
  }
  end_time <- Sys.time()
  cat(sprintf("Application running time: %#.3f minutes",
              (end_time - start_time) / 60 ))
  return(list("parameters" = parameters, "costs" = costs))
}





model <- function(X,
                  Y,
                  X_test,
                  Y_test,
                  layers_dims,
                  hidden_layer_act,
                  output_layer_act,
                  optimizer,
                  learning_rate,
                  mini_batch_size,
                  num_epochs,
                  initialization,
                  beta,
                  beta1,
                  beta2,
                  epsilon,
                  print_cost = F){
  costs <- NULL
  t = 0
  set.seed = 1
  seed = 10
  parameters = initialize_params(layers_dims, initialization)
  v = initialize_adam(parameters)[["V"]]
  s = initialize_adam(parameters)[["S"]]
  velocity = initialize_velocity(parameters)
  start_time <- Sys.time()
  for(i in 0:num_epochs){
    seed = seed + 1
    minibatches = random_mini_batches(X, Y, mini_batch_size, seed)
    for(batch in 1:length(minibatches)){
      mini_batch_X = (minibatches[[batch]][['mini_batch_X']])
      mini_batch_Y = minibatches[[batch]][['mini_batch_Y']]
      AL = forward_prop(mini_batch_X, parameters, hidden_layer_act,
                        output_layer_act)[['AL']]
      caches = forward_prop(mini_batch_X, parameters, hidden_layer_act,
                            output_layer_act)[['caches']]
      cost <- compute_cost(AL, mini_batch_X, mini_batch_Y, num_classes = 0,
                           output_layer_act)
      gradients = back_prop(AL, mini_batch_Y, caches, hidden_layer_act,
                            output_layer_act)
      if(optimizer == 'gd'){
        parameters = update_params(parameters, gradients, learning_rate)
      }
      else if(optimizer == 'momentum'){
        parameters = update_params_with_momentum(parameters,
                                                 gradients,
                                                 velocity,
                                                 beta,
                                                 learning_rate
        )[["parameters"]]
        velocity = update_params_with_momentum(parameters,
                                               gradients,
                                               velocity,
                                               beta,
                                               learning_rate
        )[["Velocity"]]
      }
      else if(optimizer == 'adam'){
        t = t + 1
        parameters = update_params_with_adam(parameters,
                                             gradients,
                                             v,
                                             s,
                                             t,
                                             beta1,
                                             beta2,
                                             learning_rate,
                                             epsilon
        )[["parameters"]]
        v = update_params_with_adam(parameters,
                                    gradients,
                                    v,
                                    s,
                                    t,
                                    beta1,
                                    beta2,
                                    learning_rate,
                                    epsilon
        )[["Velocity"]]
        s = update_params_with_adam(parameters,
                                    gradients,
                                    v,
                                    s,
                                    t,
                                    beta1,
                                    beta2,
                                    learning_rate,
                                    epsilon
        )[["S"]]
      }
    }
    if(print_cost == T & i %% 1000 == 0){
      print(paste0("Cost after iteration " , i, '=', cost, sep = ' '))
    }
    if(print_cost == T & i %% 100 == 0){
      costs = c(costs, cost)
    }
  }
  Y_prediction_train = predict_model(parameters, X, hidden_layer_act,
                                     output_layer_act)
  Y_prediction_test = predict_model(parameters, X_test, hidden_layer_act,
                                    output_layer_act)
  cat(sprintf("train accuracy: %05f, \n",
              (100 - mean(abs(Y_prediction_train - Y)) * 100)))
  cat(sprintf("test accuracy: %05f, \n",
              (100 - mean(abs(Y_prediction_test - Y_test)) * 100)))
  cat(sprintf("Cost after: %d, iterations is: %05f, \n", i, cost))
  end_time <- Sys.time()
  cat(sprintf("Application running time: %#.3f minutes",
              end_time - start_time ))
  return(list("parameters" = parameters, "costs" = costs))
}























