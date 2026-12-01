setwd("~/PROJET MASTER ABY/code interessant")
source("NeuroneTest.R")
################## NEURAL NETWORK######################
DeepQNetwork = setClass("DeepQNetwork" , 
                        slots = c(
                          layer_dims = "numeric",
                          parameters = "list" , 
                          hidden_layer_act = "list",
                          output_layer_act = "character",
                          learning_rate = "numeric" , 
                          initialization = "character",
                          optimizer = "character",
                          velocity = "list",
                          s = "list" , 
                          beta = "numeric" , 
                          beta1 = "numeric" , 
                          beta2 = "numeric" , 
                          epsilon = "numeric",
                          t = "numeric"
                        ) ,
                        prototype = list(
                            layer_dims = c(1 , 3 , 1) , 
                            parameters = initialize_params(c(1 , 2 , 1) , 
                                                           initialization = "He"),
                            hidden_layer_act = list("sigmoid"),
                            output_layer_act = "linear" , 
                            learning_rate = .001,
                            initialization = "He" , 
                            optimizer = "adam" ,
                            velocity = list(), 
                            s  = list() , 
                            beta = 0.9,
                            beta1 = 0.99,
                            beta2 = 0.9,
                            epsilon = 1e-8,
                            t = 0
                          )
                       
)
#prototype = list(
#  layer_dims = c(1 , 3 , 1) , 
#  parameters = initialize_params(c(1 , 3 , 1) , 
#                                 initialization = "He"),
#  hidden_layer_act = list("relu"),
#  output_layer_act = "linear" , 
#  learning_rate = .001,
#  initialization = "He" , 
#  optimizer = "adam" ,
#  velocity = list(), 
#  s  = list() , 
#  beta = 0.9,
#  beta1 = 0.99,
#  beta2 = 0.9,
#  epsilon = 1e-8,
#  t = 0
#)
setMethod("initialize",
          "DeepQNetwork",
          function(.Object,
                   layer_dims  = c(1 , 2 , 1),
                   hidden_layer_act = list("sigmoid"), 
                   output_layer_act = "linear",
                   initialization  = "He", 
                   optimizer = "adam"
          ) {
            .Object@parameters = initialize_params(layer_dims , 
                                                   initialization)
            if(optimizer == "momentum"){
              .Object@velocity = initialize_velocity(
                .Object@parameters
              )
            }else if(optimizer == "adam"){
              .Object@velocity = initialize_adam(
                .Object@parameters
              )[['V']]
              .Object@s = initialize_adam(
                .Object@parameters
              )[['S']]
            }
            return(.Object)
          })

forward  = function(object , ...){UseMethod("forward")}
setMethod("forward" , 
          signature(object = "DeepQNetwork") , 
          function(object , X){
            AL_Caches = forward_prop(X , 
                                     object@parameters , 
                                     object@hidden_layer_act , 
                                     object@output_layer_act)
            return(AL_Caches)
          })

backpropagation = function(object , ...){UseMethod("backpropagation")}
setMethod("backpropagation" , 
          signature(object = "DeepQNetwork") , 
          function(object , AL , Y , caches){
            gradients = back_prop(AL , 
                                  Y , 
                                  caches , 
                                  object@hidden_layer_act , 
                                  object@output_layer_act , 
                                  num_classes = 0
            )
            return(gradients)
          })  #retourne le gradients des matrices
update = function(object , ...){UseMethod("update")}
setMethod("update" , 
          signature(object = "DeepQNetwork") , 
          function(object , 
                   gradients){
            if(object@optimizer == "momentum"){
              liste = update_params_with_momentum(
                object@parameters , 
                gradients , 
                object@velocity , 
                object@beta , 
                object@learning_rate
              )
              object@parameters = liste[["parameters"]]
              object@velocity = liste[["Velocity"]]
              return(object)
            }else if(object@optimizer == "adam"){
              object@t = object@t + 1
              liste = update_params_with_adam(
                object@parameters , 
                gradients , 
                object@velocity , 
                object@s , 
                object@t , 
                object@beta1 , 
                object@beta2 , 
                object@learning_rate , 
                object@epsilon
              )
              object@parameters = liste[["parameters"]]
              object@velocity = liste[["Velocity"]]
              object@s = liste[["S"]]
              return(object)
              
            }else{
              object@parameters = update_params(
                object@parameters,
                gradients,
                object@learning_rate)
              return(object)
            }
            
          })

cost = function(object , ...){UseMethod("cost")}
setMethod("cost" , 
          signature(object = "DeepQNetwork") , 
          function(object , 
                   AL ,
                   X , 
                   Y , 
                   num_classes = 0){
            cout = compute_cost(AL , X, Y , 
                                num_classes , 
                                object@output_layer_act)
            return(cout)
          }
)
############################TEST###########################
options(error = recover)
t = matrix(
  runif(n = 100 , min = 1 , max = 10),
  nrow = 1
)
lr = .001
y2 = 2 + sin(t) + log(t) + rnorm(n = 100 , mean = 0 , sd = .1)
y2 = (y2 - min(y2))/(max(y2) - min(y2))  # normalize the data output
curve(expr = 2 + 3*x +  sin(x) - log(x) , from = 1 , to = 10)

nn1 = DeepQNetwork(layer_dims = c(1 , 3 , 1) , 
                   initialization = "He" , 
                   optimizer = "adam" , 
                   hidden_layer_act = list("relu") , 
                   output_layer_act = "linear",
                   learning_rate = .003)  ## ATTENTION SOMETIMES IT GIVE THE INITIALIZE PARAMETER
#nn2 = nn1sin()
#slot(nn2 , "learning_rate") = 1.0


costs1 = NULL
#costs2 = NULL
for(i in 1:5000){
  #reseau numero 1
  #browser()
  AL_CACHES1 = forward(nn1 , t)
  GRADIENTS1 = backpropagation(nn1 , AL_CACHES1$AL , y2 , AL_CACHES1$caches)
  nn1 = update(nn1 , GRADIENTS1)
  cout1 = cost(nn1 , AL_CACHES1$AL , t , y2)
  if(cout1 < 0){
    browser()
  }
  if(i%%100){
    cat("itération numero " , i , "\n")
  }
  costs1 = c(costs1 , cout1)
  #reseau numero 2n
  
  #AL_CACHES2 = forward(nn2 , t)
  #GRADIENTS2 = backpropagation(nn2 , AL_CACHES2$AL , y2 , AL_CACHES2$caches)
  #nn2 = update(nn2 , GRADIENTS2)
  #cout2 = cost(nn2 , AL_CACHES2$AL , t , y2)
  #costs2 = c(costs2 , cout2)
  #slot(nn2 , "learning_rate") = 1/(i + 1)
  #cat("new lr: " ,  nn2@learning_rate , "\n")
}

plot(costs1 , type = "l" , main = "cout par iteration" , 
     xlab = "itérations" , 
     ylab = "valeur du cout" , col = "red")
lines(costs2 , type = "l" , col = "blue")
t_axes = as.vector(matrix(seq(from = 1 , to = 40 , by = .2) , nrow = 1) )
y_hat1 = forward(nn1 , matrix(seq(from = 1 , to = 40 , by = .2) , nrow = 1))$AL
plot(t , y2)
lines(t_axes , y_hat1  , type = "l" , col = "red" , cex = 4)












######################nouvelle classe d'agent ###########################################

Agent = setClass("Agent" , 
                 slots = c(
                           mem_size = "numeric",
                           batch_size = "numeric",
                           epsilon = "numeric",
                           eps_dec = "numeric",
                           eps_min = "numeric",
                           gamma = "numeric",
                           lr = "numeric",
                           mem_count = "numeric" ,
                           n_actions = "numeric", 
                           STATE_MEM = "matrix", 
                           NEW_STATE_MEM = "matrix" , 
                           REWARD_HISTORY = "numeric" , 
                           ACTION_HISTORY = "numeric" , 
                           DONE_HISTORY = "logical" , 
                           input_dims = "numeric" , 
                           nn1 = "DeepQNetwork" , 
                           nn2 = "DeepQNetwork"
                 )  , 
                 prototype = list(
                   mem_size = 100,
                   batch_size = 50,
                   epsilon = .8,
                   eps_dec = 10e-2,
                   eps_min = .01,
                   gamma = .9,
                   lr = .003,
                   mem_count = 0 , 
                   n_actions  = c(1:50)/100,
                   STATE_MEM = matrix(0 , ncol = 2 , nrow = 100) ,
                   NEW_STATE_MEM = matrix(0 , ncol = 2 , nrow = 100), 
                   REWARD_HISTORY = numeric(100), 
                   ACTION_HISTORY = numeric(100), 
                   DONE_HISTORY = logical(100), 
                   input_dims = 1 , 
                   nn1 = DeepQNetwork( c(1 , 2 , 1) , 
                                       hidden_layer_act = list("sigmoid")),
                   nn2 = DeepQNetwork(c(1 , 2 , 1) , 
                                      hidden_layer_act =  list("sigmoid") )
                 )
                 )
setMethod("initialize",
          "Agent",
          function(.Object,
                   mem_size = 100,
                   batch_size = 50,
                   epsilon = .8,
                   eps_dec = 10e-2,
                   eps_min = .01,
                   gamma = .9,
                   lr = .003,
                   mem_count = 0 , 
                   n_actions  = c(1:50)/100,
                   STATE_MEM = matrix(0 , ncol = 2 , nrow = 100) ,
                   NEW_STATE_MEM = matrix(0 , ncol = 2 , nrow = 100), 
                   REWARD_HISTORY = numeric(100), 
                   ACTION_HISTORY = numeric(100), 
                   DONE_HISTORY = logical(100), 
                   input_dims = 1 , 
                   nn1 = DeepQNetwork( c(1 , 2 , 1) , 
                                       hidden_layer_act = list("sigmoid")  ),
                   nn2 = DeepQNetwork( c(1 , 2 , 1) , 
                                       hidden_layer_act = list("sigmoid")   )
          ) {
            .Object@NEW_STATE_MEM = t(matrix(0 , 
                                             nrow = mem_size , 
                                             ncol = input_dims))
            .Object@STATE_MEM = t(matrix(0 ,
                                         nrow = mem_size , 
                                         ncol = input_dims))
            
            .Object@REWARD_HISTORY = numeric(mem_size)
            .Object@ACTION_HISTORY = numeric(mem_size)
            .Object@DONE_HISTORY = logical(mem_size)
            .Object@nn2 = .Object@nn1
            return(.Object)
          }
          )

store_transition = function(object , ...){UseMethod("store_transition")}
setMethod("store_transition" , 
          signature(object = "Agent") , 
          function(object , state , action , reward , new_state , done){
            mem_count = object@mem_count
            mem_size = object@mem_size
            index = (mem_count + 1)%%mem_size
            object@STATE_MEM[ , index] = state
            object@ACTION_HISTORY[index] = action
            object@REWARD_HISTORY[index] = reward
            object@NEW_STATE_MEM[ , index] = new_state
            object@DONE_HISTORY[index] = done
            object@mem_count = mem_count + 1
            return(object)
          })
choose_action = function(object , ...){UseMethod("choose_action")}
setMethod("choose_action" , 
          signature(object = "Agent") , 
          function(object , state , MDP){
            eps = object@epsilon
            actions = object@n_actions
            if(runif(1) < eps){
              act = sample(actions , size = 1)
              return(act)
            }else{
              v.hat = -Inf
              act = NULL
              for(a in actions){
                #v = state - a*state + object@Weights%*%matrix(c(state - a*state , 1) , ncol = 1)
                v =  state - a*state + forward(object@nn1 , state )$AL  # GAMMA HADINO!!!
                if(v > v.hat){
                  v.hat = v
                  act = a
                }
              }
              return(act)
            }
          }
)






































