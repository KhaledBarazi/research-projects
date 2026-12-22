version 15
clear all
set more off
use "bonus_trial.dta", clear
assert _N==15534
isid id
drop if enrollment_week==0
assert _N==15235
destring treatment, generate(arm)
assert inrange(arm,0,6)
gen byte offer=arm>0
gen byte weeks=0
gen double cash=0
forvalues w=1/52 {
 assert inrange(netpay`w',1,209) | inrange(netpay`w',994,999)
 replace cash=cash+netpay`w' if inrange(netpay`w',1,209)
 replace weeks=weeks+inrange(netpay`w',1,209)
}
gen byte early=weeks<entitlement_duration & !inrange(netpay52,1,209)
summarize weeks if !offer
assert abs(r(mean)-14.29)<0.00501
foreach y in weeks early cash {
 regress `y' i.offer i.enrollment_week, vce(robust)
 lincom 1.offer
 regress `y' i.arm i.enrollment_week, vce(robust)
}

