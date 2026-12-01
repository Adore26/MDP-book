setwd("~/PROJET MASTER ABY/code interessant")
source("NEURALNETPOSTDECISION.R")
setClass("AgentPolicy"   , slots = list(
  theta = "matrix" , 
  alpha = "numeric" , 
  gamma = "numeric"
)  )

AgentPolicy = function(theta = matrix(c(1 , 1 , 1 , 1) , nrow = 1) ,
                       alpha = .01 , gamma = .9){
  return(new("AgentPolicy" , 
             theta = theta , 
             alpha = alpha , 
             gamma = gamma ) )
}
a = AgentPolicy()
logistic = function(object , x){
  den = 1 + exp(object@theta%*%x)
  return(1/den)
}
probs = function(object , x){
  p = logistic(object , x)
  return(c(p , 1 - p))
}
act = function(object , x){
  prob = probs(object , x)
  L = length(prob)
  action = sample(c(1:L) , 1 , prob = prob)
  return(list(
    action = action , 
    proba = prob[action]
  ))
}
grad_log_p = function(object , x){
  #calculate the grad
  grad_log_p0 = x - x*as.vector(logistic(object , x))
  grad_log_p1 = -x*as.vector(logistic(object , x))
  return(
    matrix(c(grad_log_p0 , grad_log_p1) , 
           nrow = 2 , byrow = TRUE)
    )
}
grad_log_p_dot_reward = function(
  grad_log_p , 
  actions , discounted_reward
){
  return(grad_log_p%*%discounted_reward)
}
discount_reward = function(object , rewards){
  discounted = numeric(length(rewards))
  d = rewards*( object@gamma^(c( 0:(length(rewards) - 1)) )  )
  return(list(
    reward = d , 
    cumsum = cumsum(d)
  ))
}

update = function(object , rewards , obs , actions){
  
}


























