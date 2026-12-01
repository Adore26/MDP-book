setwd("~/PROJET MASTER ABY/code interessant")
source("NeuroneTest.R")

###############################################################
t = matrix(
  runif(n = 100 , min = 1 , max = 10),
  nrow = 1
  )
lr = .001
y = 2 + 3*t + sin(t) - log(t) + rnorm(n = 100 , mean = 0 , sd = .1)
y2 = (y - min(y))/(max(y) - min(y))  # normalize the data output

f_x = function(t){
  return(2 + 3*t + sin(t) - log(t))
}
nn1 = DeepQNetwork(c(1 ,3, 1) , 
                   hidden_layer_act = list("sigmoid"),
                   output_layer_act = "linear",
                   initialization = "He" ,
                   optimizer = "adam" , 
                   reg = TRUE )
costs = NULL
for(i in 1:5000){
  
  AL_CACHES = forward(nn1 , t)
  GRADIENTS = backpropagation(nn1 , AL_CACHES$AL , y2 ,
                              AL_CACHES$caches ,
                              AL_CACHES$dropout_matrix)
  nn1 = update(nn1 , GRADIENTS)
  cout = cost(nn1 , AL_CACHES$AL , t , y2)
  costs = c(costs , cout)
}

plot(costs , type = "l" , main = "cout par iteration" , 
     xlab = "itérations" , 
     ylab = "valeur du cout")

t_axes = as.vector(matrix(seq(from = 1 , to = 10 , by = .2) , nrow = 1) )
y_hat1 = forward(nn1 , matrix(seq(from = 1 , to = 10 , by = .2) , nrow = 1))$AL
real_y = f_x(t_axes)
real_y = (real_y - min(real_y))/(max(real_y) - min(real_y))
plot(t , y2)
lines(t_axes , y_hat1  , type = "l" , col = "red" , cex = 4)
lines(t_axes , real_y , type = "l" , col = "blue" , cex = 4)
text(2 , .8 , expression(y = 2 + 3*t + sin(t) - log(t) + epsilon) )
legend(2 , .6 , c("echantillon" , "estimation" , "vrai valeur") , 
       col = c("black" , "red" , "blue") ,  lty = 1:3 )


###########################################################
setClass("DeepQNetwork", slots = list(layer_dims = "numeric",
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
                          t = "numeric",
                          reg = "logical" , 
                          keep_prob = "numeric" , 
                          lambd = "numeric"
                        ) )

# CONSTRUCTOR
DeepQNetwork = function(layer_dims = c(1 , 10 , 10 , 1) , 
                        parameters = initialize_params(c(1 , 10 , 10 , 1) , 
                                                       initialization = "He"),
                        hidden_layer_act = list("sigmoid" , "sigmoid"),
                        output_layer_act = "sigmoid" , 
                        learning_rate = .001,
                        initialization = "He" , 
                        optimizer = "adam" ,
                        velocity = list(), 
                        s  = list() , 
                        beta = 0.9,
                        beta1 = 0.99,
                        beta2 = 0.9,
                        epsilon = 1e-8,
                        t = 0 , 
                        reg = FALSE , 
                        keep_prob = 1 , 
                        lambd = 0){
  
  parameters = initialize_params(layer_dims , initialization)
  if(optimizer == "momentum"){
    velocity = initialize_velocity(parameters)
  }else if(optimizer == "adam"){
    velocity = initialize_adam(parameters)[['V']]
    s = initialize_adam(parameters)[['S']]
  }
  return(new("DeepQNetwork" , layer_dims = layer_dims , 
             parameters = parameters ,
             hidden_layer_act = hidden_layer_act ,
             output_layer_act = output_layer_act , 
             learning_rate = learning_rate,
             initialization  = initialization,
             optimizer = optimizer , 
             velocity = velocity, 
             s = s , beta = beta , beta1 = beta1 , beta2 = beta2 , 
             epsilon  = epsilon, t = t , 
             reg = reg , keep_prob = keep_prob , lambd = lambd
             ))
}


forward  = function(object , ...){UseMethod("forward")}
setMethod("forward" , 
          signature(object = "DeepQNetwork") , 
          function(object , X){
            if(object@reg == FALSE){
              AL_Caches = forward_prop(X , 
                                       object@parameters , 
                                       object@hidden_layer_act , 
                                       object@output_layer_act)
            }
            else if(object@reg == TRUE){
              AL_Caches = forward_prop_Reg(X , 
                                           object@parameters ,
                                           object@hidden_layer_act , 
                                           object@output_layer_act ,
                                           object@keep_prob)
            }
            
            return(AL_Caches)
          })

backpropagation = function(object , ...){UseMethod("backpropagation")}
setMethod("backpropagation" , 
          signature(object = "DeepQNetwork") , 
          function(object , AL , Y , caches , dropout_matrix = numeric(0)){
            if(object@reg == FALSE){
              gradients = back_prop(AL , 
                                    Y , 
                                    caches , 
                                    object@hidden_layer_act , 
                                    object@output_layer_act , 
                                    num_classes = 0
              )
            }
            else if(object@reg == TRUE){
              prob = 1
              lambda = 0
              gradients = back_prop_Reg(AL ,
                                        Y , 
                                        caches , 
                                        object@hidden_layer_act , 
                                        object@output_layer_act ,
                                        prob,
                                        dropout_matrix,
                                        lambda , 
                                        num_classes = 0
                                        )
            }
            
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
            if(object@reg == FALSE){
              cout = compute_cost(AL , X, Y , 
                                  num_classes , 
                                  object@output_layer_act)
            }else if(object@reg == TRUE){
              cout = compute_cost_with_Reg(AL , X , Y , num_classes , 
                                           object@parameters , 
                                           object@lambd , 
                                           object@output_layer_act)
            }
            return(cout)
          }
          )



















