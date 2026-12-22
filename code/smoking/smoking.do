version 15
clear all
set more off
use "cchs_pooled_all_rows.dta", clear
assert _N==781303
generate int first_month = ym(wave,1)
generate int last_month = ym(wave,12)
replace first_month = ym(2000,9) if wave == 2001
replace last_month = ym(2001,11) if wave == 2001
replace last_month = ym(2005,1) if wave == 2004
replace last_month = ym(2008,12) if wave == 2007
replace first_month = ym(2008,12) if wave == 2008
replace last_month = ym(2009,11) if wave == 2008
replace last_month = ym(2010,12) if wave == 2009
generate int ban_month = .
replace ban_month = ym(2003,5) if province == 11
replace ban_month = ym(2004,10) if inlist(province,13,46)
replace ban_month = ym(2005,1) if province == 47
replace ban_month = ym(2005,6) if province == 10
replace ban_month = ym(2006,6) if inlist(province,24,35)
replace ban_month = ym(2006,12) if province == 12
replace ban_month = ym(2008,1) if province == 48
replace ban_month = ym(2008,4) if province == 59
format first_month last_month ban_month %tm
generate byte exposure = 2 if !missing(ban_month)
replace exposure = 0 if last_month < ban_month & !missing(ban_month)
replace exposure = 1 if first_month > ban_month & !missing(ban_month)
replace exposure = 1 if province == 47 & wave == 2005
keep if inlist(exposure,0,1) & !inlist(wave,2008,2010) & inlist(raw_status,1,2,3)
assert _N==623549
gen double y=100*inlist(raw_status,1,2)
reg y exposure i.province i.wave, vce(cluster province)
assert abs(_b[exposure]+1.073)<.001
* Optional boottest package. Webb weights for the ten-cluster sensitivity test.
capture which boottest
if !_rc {
 boottest exposure, cluster(province) weighttype(webb) reps(9999) seed(607) nograph
}
else display "boottest not installed. Bootstrap skipped."
reg y exposure i.province i.wave if wave!=2007, vce(cluster province)
* Repeated cross-sections. Equal province weights within each group.
* Group-time contrasts use the latest uncontaminated common pre-wave.
* Restrict controls to provinces still untreated for the full target wave.
* No extrapolation after the last untreated comparison vanishes.
collapse (mean) y (first) exposure ban_month, by(province wave)
isid province wave
preserve
keep if inlist(wave,2003,2005) & inlist(province,13,46,12,24,35,48,59)
reshape wide y exposure, i(province ban_month) j(wave)
gen diff=y2005-y2003
reg diff exposure2005
assert abs(_b[exposure2005]+1.258)<.002
restore
levelsof ban_month, local(groups)
foreach g of local groups {
 quietly summarize wave if ban_month==`g' & exposure==0, meanonly
 local b=r(max)
 quietly levelsof wave if ban_month==`g' & exposure==1, local(periods)
 foreach p of local periods {
  preserve
  keep if inlist(wave,`b',`p')
  reshape wide y exposure, i(province ban_month) j(wave)
  keep if exposure`b'==0 & (ban_month==`g' | exposure`p'==0)
  gen delta=y`p'-y`b'
  gen byte treated=ban_month==`g'
  quietly count if !treated & !missing(delta)
  if r(N)>0 {
   quietly summarize delta if treated, meanonly
   local mt=r(mean)
   quietly summarize delta if !treated, meanonly
   display "Cohort " %tm `g' " base `b' wave `p' ATT " `mt'-r(mean)
  }
  restore
 }
}

